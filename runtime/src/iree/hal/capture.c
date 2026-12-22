// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/capture.h"

#include <stddef.h>

#include "iree/hal/detail.h"
#include "iree/hal/device.h"
#include "iree/hal/resource.h"

#define _VTABLE_DISPATCH(capture_set, method_name) \
  IREE_HAL_VTABLE_DISPATCH(capture_set, iree_hal_capture_set, method_name)

//===----------------------------------------------------------------------===//
// Capture counters
//===----------------------------------------------------------------------===//

IREE_API_EXPORT iree_string_view_t
iree_hal_capture_metric_name(iree_hal_capture_metric_t metric) {
  switch (metric) {
    case IREE_HAL_CAPTURE_METRIC_WORKITEMS:
      return IREE_SV("workitems");
    case IREE_HAL_CAPTURE_METRIC_SUBGROUPS:
      return IREE_SV("subgroups");
    case IREE_HAL_CAPTURE_METRIC_INSTRUCTIONS:
      return IREE_SV("instructions");
    case IREE_HAL_CAPTURE_METRIC_VECTOR_INSTRUCTIONS:
      return IREE_SV("vector-instructions");
    case IREE_HAL_CAPTURE_METRIC_SCALAR_INSTRUCTIONS:
      return IREE_SV("scalar-instructions");
    default:
      return iree_string_view_empty();
  }
}

// Verifies that |queue_family| and its device can create captures.
static iree_status_t iree_hal_capture_check_queue_family(
    const iree_hal_queue_family_t* queue_family) {
  const iree_hal_queue_family_spec_t* family_spec =
      iree_hal_queue_family_spec(queue_family);
  if (IREE_UNLIKELY(!iree_any_bit_set(
          family_spec->flags,
          IREE_HAL_QUEUE_FAMILY_SPEC_FLAG_COMMAND_CAPTURES))) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "queue family %u does not support captures",
                            iree_hal_queue_family_ordinal(queue_family));
  }
  // Devices that forward another device's specification can lack the methods.
  const iree_hal_device_t* device = iree_hal_queue_family_device(queue_family);
  if (IREE_UNLIKELY(!IREE_HAL_VTABLE_DISPATCH(device, iree_hal_device,
                                              query_capture_counters) ||
                    !IREE_HAL_VTABLE_DISPATCH(device, iree_hal_device,
                                              create_capture_set))) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "device does not implement captures");
  }
  return iree_ok_status();
}

IREE_API_EXPORT iree_status_t iree_hal_capture_query_counters(
    const iree_hal_queue_family_t* queue_family, iree_host_size_t capacity,
    iree_hal_capture_counter_info_t* out_counters,
    iree_host_size_t* out_count) {
  IREE_ASSERT_ARGUMENT(queue_family);
  IREE_ASSERT_ARGUMENT(!capacity || out_counters);
  IREE_ASSERT_ARGUMENT(out_count);
  *out_count = 0;
  IREE_RETURN_IF_ERROR(iree_hal_capture_check_queue_family(queue_family));
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_hal_device_t* device = iree_hal_queue_family_device(queue_family);
  iree_status_t status =
      IREE_HAL_VTABLE_DISPATCH(device, iree_hal_device, query_capture_counters)(
          device, queue_family, capacity, out_counters, out_count);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

IREE_API_EXPORT const iree_hal_capture_counter_info_t*
iree_hal_capture_find_counter(iree_host_size_t count,
                              const iree_hal_capture_counter_info_t* counters,
                              iree_string_view_t name) {
  IREE_ASSERT_ARGUMENT(!count || counters);
  if (iree_string_view_is_empty(name)) {
    return NULL;
  }
  const iree_hal_capture_counter_info_t* metric_match = NULL;
  for (iree_host_size_t i = 0; i < count; ++i) {
    if (iree_string_view_equal(counters[i].name, name)) {
      return &counters[i];
    }
    const bool verified = iree_any_bit_set(
        counters[i].flags, IREE_HAL_CAPTURE_COUNTER_FLAG_VERIFIED);
    if ((!metric_match ||
         (verified &&
          !iree_any_bit_set(metric_match->flags,
                            IREE_HAL_CAPTURE_COUNTER_FLAG_VERIFIED))) &&
        iree_string_view_equal(iree_hal_capture_metric_name(counters[i].metric),
                               name)) {
      metric_match = &counters[i];
    }
  }
  return metric_match;
}

//===----------------------------------------------------------------------===//
// iree_hal_capture_set_t
//===----------------------------------------------------------------------===//

IREE_HAL_API_RETAIN_RELEASE(capture_set);

static iree_status_t iree_hal_capture_set_params_validate(
    const iree_hal_capture_set_params_t* params) {
  const iree_hal_capture_set_flags_t known_flags =
      IREE_HAL_CAPTURE_SET_FLAG_STABLE_CLOCKS;
  if (IREE_UNLIKELY(params->flags & ~known_flags)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unknown capture set flags: 0x%08" PRIx32,
                            params->flags & ~known_flags);
  }
  switch (params->kind) {
    case IREE_HAL_CAPTURE_KIND_COUNTERS:
      if (IREE_UNLIKELY(!params->counter_count || !params->counter_ids)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "a counter set requires at least one counter");
      }
      if (IREE_UNLIKELY(params->trace.partition_length ||
                        params->trace.selections.count)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "a counter set has no trace parameters");
      }
      break;
    case IREE_HAL_CAPTURE_KIND_EXECUTION_TRACE:
      if (IREE_UNLIKELY(params->counter_count)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "an execution trace has no counters");
      }
      break;
    default:
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unknown capture kind %" PRIu32, params->kind);
  }
  for (iree_host_size_t i = 1; i < params->counter_count; ++i) {
    for (iree_host_size_t j = 0; j < i; ++j) {
      if (IREE_UNLIKELY(params->counter_ids[i] == params->counter_ids[j])) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "capture set selects counter 0x%016" PRIx64
                                " more than once",
                                params->counter_ids[i]);
      }
    }
  }
  return iree_ok_status();
}

IREE_API_EXPORT iree_status_t
iree_hal_capture_set_create(const iree_hal_queue_family_t* queue_family,
                            const iree_hal_capture_set_params_t* params,
                            iree_hal_capture_set_t** out_capture_set) {
  IREE_ASSERT_ARGUMENT(queue_family);
  IREE_ASSERT_ARGUMENT(params);
  IREE_ASSERT_ARGUMENT(out_capture_set);
  *out_capture_set = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_capture_set_params_validate(params));
  IREE_RETURN_IF_ERROR(iree_hal_capture_check_queue_family(queue_family));
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_hal_device_t* device = iree_hal_queue_family_device(queue_family);
  iree_hal_capture_set_t* capture_set = NULL;
  iree_status_t status =
      IREE_HAL_VTABLE_DISPATCH(device, iree_hal_device, create_capture_set)(
          device, queue_family, params, &capture_set);
  if (iree_status_is_ok(status)) {
    *out_capture_set = capture_set;
  } else {
    iree_hal_capture_set_release(capture_set);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

IREE_API_EXPORT void iree_hal_capture_set_initialize(
    const iree_hal_queue_family_t* queue_family,
    const iree_hal_capture_set_info_t* info,
    const iree_hal_capture_set_vtable_t* vtable,
    iree_hal_capture_set_t* out_capture_set) {
  iree_hal_resource_initialize(vtable, &out_capture_set->resource);
  out_capture_set->queue_family = queue_family;
  out_capture_set->info = *info;
}

IREE_API_EXPORT const iree_hal_queue_family_t*
iree_hal_capture_set_queue_family(const iree_hal_capture_set_t* capture_set) {
  IREE_ASSERT_ARGUMENT(capture_set);
  return capture_set->queue_family;
}

IREE_API_EXPORT const iree_hal_capture_set_info_t* iree_hal_capture_set_info(
    const iree_hal_capture_set_t* capture_set) {
  IREE_ASSERT_ARGUMENT(capture_set);
  return &capture_set->info;
}

// Verifies that |result| can hold one interval of a set of the given |kind|.
static iree_status_t iree_hal_capture_set_check_result(
    const iree_hal_capture_set_info_t* info, iree_hal_capture_kind_t kind,
    iree_const_byte_span_t result) {
  if (IREE_UNLIKELY(info->kind != kind)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        kind == IREE_HAL_CAPTURE_KIND_COUNTERS
            ? "capture set records an execution trace, not counters"
            : "capture set records counters, not an execution trace");
  }
  if (IREE_UNLIKELY(result.data_length != info->result_length)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "capture result is %" PRIhsz
                            " bytes but the set writes %" PRIdsz,
                            result.data_length, info->result_length);
  }
  if (IREE_UNLIKELY(!iree_host_ptr_has_alignment(result.data, 8))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "capture result requires eight-byte alignment");
  }
  return iree_ok_status();
}

IREE_API_EXPORT iree_status_t iree_hal_capture_set_decode(
    const iree_hal_capture_set_t* capture_set, iree_const_byte_span_t result,
    iree_host_size_t value_capacity, iree_hal_capture_value_t* out_values,
    iree_hal_capture_result_flags_t* out_flags) {
  IREE_ASSERT_ARGUMENT(capture_set);
  IREE_ASSERT_ARGUMENT(out_values);
  IREE_ASSERT_ARGUMENT(out_flags);
  *out_flags = IREE_HAL_CAPTURE_RESULT_FLAG_NONE;
  const iree_hal_capture_set_info_t* info = &capture_set->info;
  IREE_RETURN_IF_ERROR(iree_hal_capture_set_check_result(
      info, IREE_HAL_CAPTURE_KIND_COUNTERS, result));
  if (IREE_UNLIKELY(value_capacity < info->value_count)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "capture result has %" PRIhsz
                            " values but storage holds %" PRIhsz,
                            info->value_count, value_capacity);
  }
  return _VTABLE_DISPATCH(capture_set, decode)(capture_set, result, out_values,
                                               out_flags);
}

IREE_API_EXPORT iree_status_t iree_hal_capture_set_decode_trace(
    const iree_hal_capture_set_t* capture_set, iree_const_byte_span_t result,
    iree_host_size_t partition_capacity,
    iree_hal_capture_trace_partition_t* out_partitions,
    iree_hal_capture_result_flags_t* out_flags) {
  IREE_ASSERT_ARGUMENT(capture_set);
  IREE_ASSERT_ARGUMENT(out_partitions);
  IREE_ASSERT_ARGUMENT(out_flags);
  *out_flags = IREE_HAL_CAPTURE_RESULT_FLAG_NONE;
  const iree_hal_capture_set_info_t* info = &capture_set->info;
  IREE_RETURN_IF_ERROR(iree_hal_capture_set_check_result(
      info, IREE_HAL_CAPTURE_KIND_EXECUTION_TRACE, result));
  if (IREE_UNLIKELY(partition_capacity < info->trace.partition_count)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "execution trace has %" PRIu32
                            " partitions but storage holds %" PRIhsz,
                            info->trace.partition_count, partition_capacity);
  }
  return _VTABLE_DISPATCH(capture_set, decode_trace)(capture_set, result,
                                                     out_partitions, out_flags);
}
