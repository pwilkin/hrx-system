// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/command/counter_capture.h"

#include <string.h>

// Resolves |names| against the counters of |queue_family|.
static iree_status_t loom_counter_capture_select(
    const iree_hal_queue_family_t* queue_family, iree_string_view_list_t names,
    iree_allocator_t host_allocator, loom_counter_capture_t* capture) {
  iree_host_size_t count = 0;
  iree_status_t status =
      iree_hal_capture_query_counters(queue_family, 0, NULL, &count);
  if (!iree_status_is_out_of_range(status)) {
    IREE_RETURN_IF_ERROR(status);
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "the dispatch queue has no counters");
  }
  iree_status_free(status);
  iree_hal_capture_counter_info_t* counters = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      host_allocator, count, sizeof(*counters), (void**)&counters));
  status =
      iree_hal_capture_query_counters(queue_family, count, counters, &count);
  for (iree_host_size_t i = 0; iree_status_is_ok(status) && i < names.count;
       ++i) {
    const iree_hal_capture_counter_info_t* counter =
        iree_hal_capture_find_counter(count, counters, names.values[i]);
    if (counter) {
      capture->counters[capture->counter_count++] = *counter;
    } else {
      status = iree_make_status(
          IREE_STATUS_NOT_FOUND, "the dispatch queue has no counter `%.*s`",
          (int)names.values[i].size, names.values[i].data);
    }
  }
  iree_allocator_free(host_allocator, counters);
  return status;
}

static iree_status_t loom_counter_capture_allocate_slots(
    iree_hal_pool_t* pool, iree_host_size_t slot_count,
    loom_counter_capture_t* capture) {
  const iree_hal_capture_set_info_t* info =
      iree_hal_capture_set_info(capture->set);
  iree_device_size_t length = 0;
  if (!iree_device_size_checked_align(
          info->result_length, info->result_alignment, &capture->slot_stride) ||
      !iree_device_size_checked_mul(capture->slot_stride, slot_count,
                                    &length)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "counter results exceed the addressable range");
  }
  capture->slot_count = slot_count;
  IREE_RETURN_IF_ERROR(iree_hal_pool_allocate_buffer(
      pool,
      iree_hal_make_pool_reservation_request(length, info->result_alignment),
      iree_infinite_timeout(), &capture->buffer));
  return loom_counter_capture_reset(capture, slot_count);
}

iree_status_t loom_counter_capture_initialize(
    const iree_hal_queue_family_t* queue_family, iree_hal_pool_t* pool,
    iree_host_size_t slot_count, iree_string_view_list_t names,
    iree_allocator_t host_allocator, loom_counter_capture_t* out_capture) {
  if (names.count == 0 || names.count > LOOM_COUNTER_CAPTURE_MAX_COUNTERS) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "a capture requires between 1 and %d counters, got %" PRIhsz,
        LOOM_COUNTER_CAPTURE_MAX_COUNTERS, names.count);
  }
  loom_counter_capture_t capture = {0};
  iree_status_t status = loom_counter_capture_select(queue_family, names,
                                                     host_allocator, &capture);
  if (iree_status_is_ok(status)) {
    iree_hal_capture_counter_id_t ids[LOOM_COUNTER_CAPTURE_MAX_COUNTERS] = {0};
    for (iree_host_size_t i = 0; i < capture.counter_count; ++i) {
      ids[i] = capture.counters[i].id;
    }
    const iree_hal_capture_set_params_t params = {
        .kind = IREE_HAL_CAPTURE_KIND_COUNTERS,
        .counter_count = capture.counter_count,
        .counter_ids = ids,
    };
    status = iree_hal_capture_set_create(queue_family, &params, &capture.set);
  }
  if (iree_status_is_ok(status)) {
    status = loom_counter_capture_allocate_slots(pool, slot_count, &capture);
  }
  if (iree_status_is_ok(status)) {
    *out_capture = capture;
  } else {
    loom_counter_capture_deinitialize(&capture);
  }
  return status;
}

void loom_counter_capture_deinitialize(loom_counter_capture_t* capture) {
  iree_hal_buffer_release(capture->buffer);
  iree_hal_capture_set_release(capture->set);
  *capture = (loom_counter_capture_t){0};
}

iree_hal_buffer_ref_t loom_counter_capture_slot(
    const loom_counter_capture_t* capture, iree_host_size_t slot) {
  IREE_ASSERT_LT(slot, capture->slot_count);
  return iree_hal_make_buffer_ref(
      capture->buffer, slot * capture->slot_stride,
      iree_hal_capture_set_info(capture->set)->result_length);
}

iree_status_t loom_counter_capture_reset(loom_counter_capture_t* capture,
                                         iree_host_size_t slot_count) {
  IREE_ASSERT_LE(slot_count, capture->slot_count);
  return iree_hal_buffer_map_zero(capture->buffer, /*byte_offset=*/0,
                                  slot_count * capture->slot_stride);
}

// Adds the |value_count| instances of one counter in one interval.
static void loom_counter_capture_reduce(bool first, uint32_t value_count,
                                        const iree_hal_capture_value_t* values,
                                        loom_captured_counter_t* counter) {
  counter->instance_count = value_count;
  for (uint32_t i = 0; i < value_count; ++i) {
    const bool initial = first && i == 0;
    if (counter->value_type == IREE_HAL_CAPTURE_VALUE_TYPE_FLOAT64) {
      const double value = values[i].f64;
      counter->total.f64 = initial ? value : counter->total.f64 + value;
      counter->minimum.f64 =
          initial ? value : iree_min(counter->minimum.f64, value);
      counter->maximum.f64 =
          initial ? value : iree_max(counter->maximum.f64, value);
    } else {
      const uint64_t value = values[i].u64;
      counter->total.u64 = initial ? value : counter->total.u64 + value;
      counter->minimum.u64 =
          initial ? value : iree_min(counter->minimum.u64, value);
      counter->maximum.u64 =
          initial ? value : iree_max(counter->maximum.u64, value);
    }
  }
}

static void loom_counter_capture_describe(
    const iree_hal_capture_counter_info_t* definition,
    loom_captured_counter_t* counter) {
  *counter = (loom_captured_counter_t){
      .name_length = iree_min(definition->name.size, sizeof(counter->name)),
      .metric = definition->metric,
      .unit = definition->unit,
      .value_type = definition->value_type,
      .instance = definition->instance,
      .attribution = definition->attribution,
      .flags = definition->flags,
  };
  memcpy(counter->name, definition->name.data, counter->name_length);
}

iree_status_t loom_counter_capture_collect(
    const loom_counter_capture_t* capture, iree_host_size_t slot,
    iree_allocator_t host_allocator, loom_counter_capture_result_t* result) {
  const iree_hal_capture_set_info_t* info =
      iree_hal_capture_set_info(capture->set);
  iree_hal_capture_value_t* values = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      host_allocator, info->value_count, sizeof(*values), (void**)&values));
  const iree_hal_buffer_ref_t source = loom_counter_capture_slot(capture, slot);
  iree_hal_capture_result_flags_t flags = IREE_HAL_CAPTURE_RESULT_FLAG_NONE;
  iree_hal_buffer_mapping_t mapping = {{0}};
  iree_status_t status = iree_hal_buffer_map_range(
      source.buffer, IREE_HAL_MAPPING_MODE_SCOPED, IREE_HAL_MEMORY_ACCESS_READ,
      IREE_HAL_BUFFER_MAP_FLAG_NONE, source.offset, source.length, &mapping);
  if (iree_status_is_ok(status)) {
    if (!iree_all_bits_set(iree_hal_buffer_memory_type(source.buffer),
                           IREE_HAL_MEMORY_TYPE_HOST_COHERENT)) {
      status = iree_hal_buffer_mapping_invalidate_range(&mapping, 0,
                                                        IREE_HAL_WHOLE_BUFFER);
    }
    if (iree_status_is_ok(status)) {
      status = iree_hal_capture_set_decode(
          capture->set,
          iree_make_const_byte_span(mapping.contents.data,
                                    mapping.contents.data_length),
          info->value_count, values, &flags);
    }
    status = iree_status_join(status, iree_hal_buffer_unmap_range(&mapping));
  }
  if (iree_status_is_ok(status)) {
    const bool first = result->interval_count == 0;
    result->contended |=
        iree_any_bit_set(flags, IREE_HAL_CAPTURE_RESULT_FLAG_CONTENDED);
    result->counter_count = info->counter_count;
    for (iree_host_size_t i = 0; i < info->counter_count; ++i) {
      if (first) {
        loom_counter_capture_describe(&capture->counters[i],
                                      &result->counters[i]);
      }
      loom_counter_capture_reduce(first, info->counters[i].value_count,
                                  &values[info->counters[i].value_offset],
                                  &result->counters[i]);
    }
    ++result->interval_count;
  }
  iree_allocator_free(host_allocator, values);
  return status;
}

static iree_string_view_t loom_counter_capture_unit_name(
    iree_hal_capture_unit_t unit) {
  switch (unit) {
    case IREE_HAL_CAPTURE_UNIT_COUNT:
      return IREE_SV("count");
    case IREE_HAL_CAPTURE_UNIT_CYCLES:
      return IREE_SV("cycles");
    case IREE_HAL_CAPTURE_UNIT_BYTES:
      return IREE_SV("bytes");
    case IREE_HAL_CAPTURE_UNIT_PERCENTAGE:
      return IREE_SV("percentage");
    case IREE_HAL_CAPTURE_UNIT_NANOSECONDS:
      return IREE_SV("nanoseconds");
    case IREE_HAL_CAPTURE_UNIT_BYTES_PER_SECOND:
      return IREE_SV("bytes_per_second");
    default:
      return IREE_SV("native");
  }
}

static iree_string_view_t loom_counter_capture_instance_name(
    iree_hal_capture_instance_t instance) {
  switch (instance) {
    case IREE_HAL_CAPTURE_INSTANCE_COMPUTE_PARTITION:
      return IREE_SV("compute_partition");
    case IREE_HAL_CAPTURE_INSTANCE_COMPUTE_UNIT:
      return IREE_SV("compute_unit");
    case IREE_HAL_CAPTURE_INSTANCE_HOST_WORKER:
      return IREE_SV("host_worker");
    default:
      return IREE_SV("device");
  }
}

static iree_status_t loom_counter_capture_write_value_field(
    const loom_captured_counter_t* counter, iree_string_view_t name,
    iree_hal_capture_value_t value, loom_json_object_writer_t* object) {
  if (counter->value_type != IREE_HAL_CAPTURE_VALUE_TYPE_FLOAT64) {
    return loom_json_object_write_uint64_field(object, name, value.u64);
  }
  IREE_RETURN_IF_ERROR(loom_json_object_begin_field(object, name));
  return loom_json_write_f64(object->stream, value.f64);
}

static iree_status_t loom_counter_capture_write_counter(
    const loom_captured_counter_t* counter, loom_output_stream_t* stream) {
  loom_json_object_writer_t object;
  IREE_RETURN_IF_ERROR(loom_json_object_begin(stream, &object));
  IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
      &object, IREE_SV("name"),
      iree_make_string_view(counter->name, counter->name_length)));
  IREE_RETURN_IF_ERROR(loom_json_object_write_string_field_if_nonempty(
      &object, IREE_SV("metric"),
      iree_hal_capture_metric_name(counter->metric)));
  IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
      &object, IREE_SV("unit"), loom_counter_capture_unit_name(counter->unit)));
  IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
      &object, IREE_SV("attribution"),
      counter->attribution == IREE_HAL_CAPTURE_ATTRIBUTION_INTERVAL
          ? IREE_SV("interval")
          : IREE_SV("device")));
  IREE_RETURN_IF_ERROR(loom_json_object_write_bool_field(
      &object, IREE_SV("verified"),
      iree_any_bit_set(counter->flags,
                       IREE_HAL_CAPTURE_COUNTER_FLAG_VERIFIED)));
  IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
      &object, IREE_SV("instance"),
      loom_counter_capture_instance_name(counter->instance)));
  IREE_RETURN_IF_ERROR(loom_json_object_write_uint32_field(
      &object, IREE_SV("instance_count"), counter->instance_count));
  // Percentages and rates of different instances do not add up.
  if (counter->unit != IREE_HAL_CAPTURE_UNIT_PERCENTAGE &&
      counter->unit != IREE_HAL_CAPTURE_UNIT_BYTES_PER_SECOND) {
    IREE_RETURN_IF_ERROR(loom_counter_capture_write_value_field(
        counter, IREE_SV("total"), counter->total, &object));
  }
  IREE_RETURN_IF_ERROR(loom_counter_capture_write_value_field(
      counter, IREE_SV("min"), counter->minimum, &object));
  IREE_RETURN_IF_ERROR(loom_counter_capture_write_value_field(
      counter, IREE_SV("max"), counter->maximum, &object));
  return loom_json_object_end(&object);
}

iree_status_t loom_counter_capture_write_counters_json(
    const loom_counter_capture_result_t* result, loom_output_stream_t* stream) {
  loom_json_array_writer_t counters;
  IREE_RETURN_IF_ERROR(loom_json_array_begin(stream, &counters));
  for (iree_host_size_t i = 0; i < result->counter_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_json_array_begin_element(&counters));
    IREE_RETURN_IF_ERROR(
        loom_counter_capture_write_counter(&result->counters[i], stream));
  }
  return loom_json_array_end(&counters);
}

iree_status_t loom_counter_capture_write_warnings_json(
    const loom_counter_capture_result_t* result,
    loom_json_array_writer_t* warnings) {
  bool device_wide = false;
  bool unverified = false;
  for (iree_host_size_t i = 0; i < result->counter_count; ++i) {
    const loom_captured_counter_t* counter = &result->counters[i];
    device_wide |=
        counter->attribution != IREE_HAL_CAPTURE_ATTRIBUTION_INTERVAL;
    unverified |= !iree_any_bit_set(counter->flags,
                                    IREE_HAL_CAPTURE_COUNTER_FLAG_VERIFIED);
  }
  if (result->contended) {
    IREE_RETURN_IF_ERROR(
        loom_json_array_write_string_element(warnings, IREE_SV("contended")));
  }
  if (device_wide) {
    IREE_RETURN_IF_ERROR(loom_json_array_write_string_element(
        warnings, IREE_SV("device_wide_counter")));
  }
  if (unverified) {
    IREE_RETURN_IF_ERROR(loom_json_array_write_string_element(
        warnings, IREE_SV("unverified_counter")));
  }
  return iree_ok_status();
}
