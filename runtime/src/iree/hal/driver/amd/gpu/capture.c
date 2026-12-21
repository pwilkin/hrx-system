// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/capture.h"

#include <errno.h>
#include <string.h>

#include "iree/hal/driver/amd/status.h"

//===----------------------------------------------------------------------===//
// Capture service
//===----------------------------------------------------------------------===//

// Returns the profiling table, or NULL when the provider lacks the extension.
static const amdf_gpu_profiling_api_t* iree_hal_amd_gpu_capture_query_api(
    const iree_hal_amd_gpu_context_t* context) {
  const void* extension = NULL;
  const amdf_status_t status = context->api->query_extension(
      AMDF_EXTENSION_GPU_PROFILING, AMDF_GPU_PROFILING_EXTENSION_VERSION_1,
      AMDF_GPU_PROFILING_EXTENSION_VERSION_LATEST, &extension);
  return amdf_status_is_ok(status) ? extension : NULL;
}

void iree_hal_amd_gpu_capture_service_initialize(
    iree_hal_amd_gpu_context_t* context,
    const iree_hal_amd_fabric_memory_options_t* control,
    iree_hal_amd_gpu_capture_service_t* out_service) {
  *out_service = (iree_hal_amd_gpu_capture_service_t){
      .context = context,
      .api = iree_hal_amd_gpu_capture_query_api(context),
      .control = control,
  };
  iree_slim_mutex_initialize(&out_service->mutex);
}

// Destroys the lease if no set needs it. Failure keeps the lease, which the
// next set reuses or the next release retries.
static void iree_hal_amd_gpu_capture_service_trim_clocks(
    iree_hal_amd_gpu_capture_service_t* service) {
  if (service->clock_user_count || !service->clock_lease) {
    return;
  }
  const amdf_status_t status =
      service->api->clock_lease_destroy(service->clock_lease);
  if (amdf_status_is_ok(status)) {
    service->clock_lease = NULL;
  } else {
    iree_hal_amd_gpu_context_report(service->context, status,
                                    "restore automatic GPU clocks");
  }
}

bool iree_hal_amd_gpu_capture_service_deinitialize(
    iree_hal_amd_gpu_capture_service_t* service) {
  IREE_ASSERT(!service->clock_user_count);
  iree_hal_amd_gpu_capture_service_trim_clocks(service);
  if (service->clock_lease) {
    return false;
  }
  iree_hal_amd_fabric_memory_deinitialize(
      service->context->api, service->context->event_sink, &service->ownership);
  iree_slim_mutex_deinitialize(&service->mutex);
  return true;
}

bool iree_hal_amd_gpu_capture_service_is_available(
    const iree_hal_amd_gpu_capture_service_t* service) {
  uint32_t count = 0;
  return service->api &&
         amdf_status_is_ok(service->api->device_enumerate_counters(
             service->context->device, 0, NULL, &count)) &&
         count != 0;
}

static iree_status_t iree_hal_amd_gpu_capture_service_check(
    const iree_hal_amd_gpu_capture_service_t* service) {
  return service->api
             ? iree_ok_status()
             : iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                                "libamdf has no GPU profiling extension");
}

static iree_hal_capture_metric_t iree_hal_amd_gpu_capture_metric(
    amdf_gpu_counter_id_t id) {
  switch (id) {
    case AMDF_GPU_COUNTER_ID_SQG_WAVES:
    case AMDF_GPU_COUNTER_ID_SQ_WAVES:
      return IREE_HAL_CAPTURE_METRIC_SUBGROUPS;
    case AMDF_GPU_COUNTER_ID_SQG_ITEMS:
      return IREE_HAL_CAPTURE_METRIC_WORKITEMS;
    case AMDF_GPU_COUNTER_ID_SQ_INSTS_ALL:
      return IREE_HAL_CAPTURE_METRIC_INSTRUCTIONS;
    case AMDF_GPU_COUNTER_ID_SQ_INSTS_VALU:
      return IREE_HAL_CAPTURE_METRIC_VECTOR_INSTRUCTIONS;
    case AMDF_GPU_COUNTER_ID_SQ_INSTS_SALU:
      return IREE_HAL_CAPTURE_METRIC_SCALAR_INSTRUCTIONS;
    default:
      return IREE_HAL_CAPTURE_METRIC_NATIVE;
  }
}

static iree_hal_capture_counter_info_t iree_hal_amd_gpu_capture_counter_info(
    const amdf_gpu_counter_info_t* info) {
  const bool is_cycles = info->unit == AMDF_GPU_COUNTER_UNIT_SHADER_CYCLES;
  return (iree_hal_capture_counter_info_t){
      .id = info->id,
      .metric = iree_hal_amd_gpu_capture_metric(info->id),
      .unit = is_cycles ? IREE_HAL_CAPTURE_UNIT_CYCLES
                        : IREE_HAL_CAPTURE_UNIT_COUNT,
      .value_type = IREE_HAL_CAPTURE_VALUE_TYPE_UINT64,
      .instance = info->scope == AMDF_GPU_COUNTER_SCOPE_SHADER_ENGINE
                      ? IREE_HAL_CAPTURE_INSTANCE_COMPUTE_PARTITION
                      : IREE_HAL_CAPTURE_INSTANCE_COMPUTE_UNIT,
      // The hardware counts wave events only for the queue that enabled
      // counting. Clock events follow the engine, whichever queue keeps it
      // busy.
      .attribution = is_cycles ? IREE_HAL_CAPTURE_ATTRIBUTION_DEVICE
                               : IREE_HAL_CAPTURE_ATTRIBUTION_INTERVAL,
      .flags = (info->flags & AMDF_GPU_COUNTER_FLAG_VERIFIED)
                   ? IREE_HAL_CAPTURE_COUNTER_FLAG_VERIFIED
                   : IREE_HAL_CAPTURE_COUNTER_FLAG_NONE,
      .value_count = info->instance_count,
      .name = iree_make_cstring_view(info->name),
      .group = iree_make_cstring_view(info->block_name),
      .description = iree_make_cstring_view(info->description),
  };
}

iree_status_t iree_hal_amd_gpu_capture_service_query_counters(
    iree_hal_amd_gpu_capture_service_t* service, iree_host_size_t capacity,
    iree_hal_capture_counter_info_t* out_counters,
    iree_host_size_t* out_count) {
  *out_count = 0;
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_capture_service_check(service));
  iree_hal_amd_gpu_context_t* context = service->context;
  uint32_t count = 0;
  IREE_RETURN_IF_ERROR(IREE_HAL_AMD_STATUS_FROM_AMDF(
      service->api->device_enumerate_counters(context->device, 0, NULL, &count),
      "device_enumerate_counters"));
  *out_count = count;
  if (capacity < count) {
    return iree_status_from_code(IREE_STATUS_OUT_OF_RANGE);
  }
  if (!count) {
    return iree_ok_status();
  }
  amdf_gpu_counter_info_t* infos = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      context->host_allocator, count, sizeof(*infos), (void**)&infos));
  iree_status_t status =
      IREE_HAL_AMD_STATUS_FROM_AMDF(service->api->device_enumerate_counters(
                                        context->device, count, infos, &count),
                                    "device_enumerate_counters");
  for (uint32_t i = 0; i < count && iree_status_is_ok(status); ++i) {
    out_counters[i] = iree_hal_amd_gpu_capture_counter_info(&infos[i]);
  }
  iree_allocator_free(context->host_allocator, infos);
  return status;
}

// Allocates the ownership range for the device's first set.
static iree_status_t iree_hal_amd_gpu_capture_service_acquire_ownership(
    iree_hal_amd_gpu_capture_service_t* service, uint64_t* out_address) {
  iree_hal_amd_gpu_context_t* context = service->context;
  iree_status_t status = iree_ok_status();
  iree_slim_mutex_lock(&service->mutex);
  if (!service->ownership_address) {
    uint64_t address = 0;
    status = iree_hal_amd_fabric_memory_allocate(
        context->api, service->control,
        IREE_HAL_AMD_GPU_PM4_CAPTURE_OWNERSHIP_LENGTH, 64, context->event_sink,
        &service->ownership, NULL);
    if (iree_status_is_ok(status)) {
      status = IREE_HAL_AMD_STATUS_FROM_AMDF(
          context->api->memory_query_address(service->ownership.handle, 0,
                                             AMDF_MEMORY_ADDRESS_GPU, &address),
          "query capture ownership address");
      if (iree_status_is_ok(status)) {
        memset(service->ownership.contents.data, 0,
               IREE_HAL_AMD_GPU_PM4_CAPTURE_OWNERSHIP_LENGTH);
        service->ownership_address = address;
      } else {
        iree_hal_amd_fabric_memory_deinitialize(
            context->api, context->event_sink, &service->ownership);
      }
    }
  }
  *out_address = service->ownership_address;
  iree_slim_mutex_unlock(&service->mutex);
  return status;
}

static iree_status_t iree_hal_amd_gpu_capture_service_acquire_clocks(
    iree_hal_amd_gpu_capture_service_t* service) {
  amdf_status_t status = AMDF_STATUS_OK;
  iree_slim_mutex_lock(&service->mutex);
  if (!service->clock_lease) {
    status = service->api->clock_lease_create(service->context->device,
                                              &service->clock_lease);
  }
  if (amdf_status_is_ok(status)) {
    ++service->clock_user_count;
  }
  iree_slim_mutex_unlock(&service->mutex);
  if (amdf_status_domain(status) == AMDF_STATUS_DOMAIN_ERRNO &&
      amdf_status_code(status) == EBUSY) {
    return iree_make_status(
        IREE_STATUS_UNAVAILABLE,
        "another process holds the GPU's stable profiling clocks");
  }
  return IREE_HAL_AMD_STATUS_FROM_AMDF(status, "clock_lease_create");
}

static void iree_hal_amd_gpu_capture_service_release_clocks(
    iree_hal_amd_gpu_capture_service_t* service) {
  iree_slim_mutex_lock(&service->mutex);
  --service->clock_user_count;
  iree_hal_amd_gpu_capture_service_trim_clocks(service);
  iree_slim_mutex_unlock(&service->mutex);
}

//===----------------------------------------------------------------------===//
// Capture set
//===----------------------------------------------------------------------===//

typedef struct iree_hal_amd_gpu_capture_set_t {
  iree_hal_capture_set_t base;
  iree_allocator_t host_allocator;
  // Borrowed from the device, which outlives the set.
  iree_hal_amd_gpu_capture_service_t* service;
  // Owned packets and result layout.
  iree_hal_amd_gpu_pm4_capture_program_t* program;
  // Whether this set counts as a user of the service's clock lease.
  bool holds_clocks;
  // Placement of each counter's values. Empty for a trace.
  iree_hal_capture_set_counter_t counters[];
} iree_hal_amd_gpu_capture_set_t;

static const iree_hal_capture_set_vtable_t iree_hal_amd_gpu_capture_set_vtable;

static void iree_hal_amd_gpu_capture_set_free(
    iree_hal_amd_gpu_capture_set_t* set) {
  if (set->holds_clocks) {
    iree_hal_amd_gpu_capture_service_release_clocks(set->service);
  }
  iree_hal_amd_gpu_pm4_capture_program_free(set->program);
  iree_allocator_free(set->host_allocator, set);
}

static void iree_hal_amd_gpu_capture_set_destroy(iree_hal_capture_set_t* base) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_hal_amd_gpu_capture_set_free((iree_hal_amd_gpu_capture_set_t*)base);
  IREE_TRACE_ZONE_END(z0);
}

// Plans the counters of |params| into the set's program and value placement.
static iree_status_t iree_hal_amd_gpu_capture_set_plan_counters(
    iree_hal_amd_gpu_capture_set_t* set,
    const iree_hal_capture_set_params_t* params) {
  iree_hal_amd_gpu_capture_service_t* service = set->service;
  amdf_gpu_counter_id_t ids[AMDF_GPU_COUNTER_LAYOUT_COUNTER_CAPACITY];
  for (iree_host_size_t i = 0; i < params->counter_count; ++i) {
    if (params->counter_ids[i] > UINT32_MAX) {
      return iree_make_status(IREE_STATUS_NOT_FOUND,
                              "queue family has no counter 0x%016" PRIx64,
                              params->counter_ids[i]);
    }
    ids[i] = (amdf_gpu_counter_id_t)params->counter_ids[i];
  }
  amdf_gpu_counter_layout_t layout = {
      .type = AMDF_STRUCTURE_TYPE_GPU_COUNTER_LAYOUT,
      .structure_size = sizeof(layout),
  };
  IREE_RETURN_IF_ERROR(IREE_HAL_AMD_STATUS_FROM_AMDF(
      service->api->device_query_counter_layout(service->context->device,
                                                (uint32_t)params->counter_count,
                                                ids, &layout),
      "device_query_counter_layout"));
  uint64_t ownership_address = 0;
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_capture_service_acquire_ownership(
      service, &ownership_address));
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_pm4_capture_program_create(
      service->api, &layout, ownership_address, set->host_allocator,
      &set->program));
  for (uint32_t i = 0; i < layout.counter_count; ++i) {
    set->counters[i] = (iree_hal_capture_set_counter_t){
        .id = layout.counters[i].id,
        .value_offset = layout.counters[i].value_offset,
        .value_count = layout.counters[i].value_count,
    };
  }
  return iree_ok_status();
}

// Applies the named choices of |params| to |out_selection|.
static iree_status_t iree_hal_amd_gpu_capture_parse_trace(
    const iree_hal_capture_trace_params_t* params,
    amdf_gpu_trace_selection_t* out_selection) {
  enum { IREE_HAL_AMD_GPU_CAPTURE_TRACE_DEFAULT_LENGTH = 16 * 1024 * 1024 };
  *out_selection = (amdf_gpu_trace_selection_t){
      .type = AMDF_STRUCTURE_TYPE_GPU_TRACE_SELECTION,
      .structure_size = sizeof(*out_selection),
      .workgroup_processor = AMDF_GPU_TRACE_PROCESSOR_FIRST_ACTIVE,
      .engine_byte_length = IREE_HAL_AMD_GPU_CAPTURE_TRACE_DEFAULT_LENGTH,
  };
  if (params->partition_length > AMDF_GPU_TRACE_MAXIMUM_ENGINE_BYTE_LENGTH) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "trace partition of %" PRIdsz
                            " bytes exceeds the hardware limit of %" PRIu64,
                            params->partition_length,
                            AMDF_GPU_TRACE_MAXIMUM_ENGINE_BYTE_LENGTH);
  }
  if (params->partition_length) {
    out_selection->engine_byte_length = iree_max(
        iree_device_align(params->partition_length,
                          AMDF_GPU_TRACE_ENGINE_BYTE_LENGTH_GRANULARITY),
        AMDF_GPU_TRACE_MINIMUM_ENGINE_BYTE_LENGTH);
  }
  const struct {
    iree_string_view_t name;
    uint32_t* value;
  } fields[] = {
      {IREE_SV("shader_engine_mask"), &out_selection->shader_engine_mask},
      {IREE_SV("workgroup_processor"), &out_selection->workgroup_processor},
      {IREE_SV("simd"), &out_selection->simd},
  };
  for (iree_host_size_t i = 0; i < params->selections.count; ++i) {
    const iree_string_pair_t* selection = &params->selections.pairs[i];
    uint32_t* target = NULL;
    for (iree_host_size_t j = 0; j < IREE_ARRAYSIZE(fields); ++j) {
      if (iree_string_view_equal(selection->key, fields[j].name)) {
        target = fields[j].value;
      }
    }
    if (!target) {
      return iree_make_status(
          IREE_STATUS_NOT_FOUND,
          "AMD GPU traces have no selection `%.*s`; expected "
          "`shader_engine_mask`, `workgroup_processor` or `simd`",
          (int)selection->key.size, selection->key.data);
    }
    if (!iree_string_view_atoi_uint32(selection->value, target)) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "trace selection `%.*s` needs an unsigned integer, not `%.*s`",
          (int)selection->key.size, selection->key.data,
          (int)selection->value.size, selection->value.data);
    }
  }
  return iree_ok_status();
}

// Plans the trace of |params| into the set's program.
static iree_status_t iree_hal_amd_gpu_capture_set_plan_trace(
    iree_hal_amd_gpu_capture_set_t* set,
    const iree_hal_capture_set_params_t* params) {
  iree_hal_amd_gpu_capture_service_t* service = set->service;
  if (service->api->extension_version <
      AMDF_GPU_PROFILING_EXTENSION_VERSION_2) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "the native provider has no thread traces");
  }
  amdf_gpu_trace_selection_t selection;
  IREE_RETURN_IF_ERROR(
      iree_hal_amd_gpu_capture_parse_trace(&params->trace, &selection));
  amdf_gpu_trace_layout_t layout = {
      .type = AMDF_STRUCTURE_TYPE_GPU_TRACE_LAYOUT,
      .structure_size = sizeof(layout),
  };
  IREE_RETURN_IF_ERROR(IREE_HAL_AMD_STATUS_FROM_AMDF(
      service->api->device_query_trace_layout(service->context->device,
                                              &selection, &layout),
      "device_query_trace_layout"));
  uint64_t ownership_address = 0;
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_capture_service_acquire_ownership(
      service, &ownership_address));
  return iree_hal_amd_gpu_pm4_capture_program_create_trace(
      service->api, &layout, ownership_address, set->host_allocator,
      &set->program);
}

// Returns the public facts of a planned |set|.
static iree_hal_capture_set_info_t iree_hal_amd_gpu_capture_set_describe(
    const iree_hal_amd_gpu_capture_set_t* set,
    const iree_hal_capture_set_params_t* params) {
  const iree_hal_amd_gpu_pm4_capture_program_t* program = set->program;
  iree_hal_capture_set_info_t info = {
      .kind = params->kind,
      .flags = params->flags,
      .counter_count = params->counter_count,
      .counters = set->counters,
      .result_length = program->result_length,
      .result_alignment = program->result_alignment,
  };
  if (program->is_trace) {
    info.trace = (iree_hal_capture_trace_info_t){
        .format = IREE_SV("amdgpu_att"),
        .partition_count = program->trace.engine_count,
        .is_verified =
            (program->trace.flags & AMDF_GPU_TRACE_LAYOUT_FLAG_VERIFIED) != 0,
    };
  } else {
    info.value_count = program->counters.value_count;
  }
  return info;
}

iree_status_t iree_hal_amd_gpu_capture_set_create(
    iree_hal_amd_gpu_capture_service_t* service,
    const iree_hal_queue_family_t* queue_family,
    const iree_hal_capture_set_params_t* params,
    iree_allocator_t host_allocator, iree_hal_capture_set_t** out_capture_set) {
  *out_capture_set = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_capture_service_check(service));
  if (params->counter_count > AMDF_GPU_COUNTER_LAYOUT_COUNTER_CAPACITY) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "the GPU counts at most %u counters at once, but "
                            "the capture set selects %" PRIhsz,
                            AMDF_GPU_COUNTER_LAYOUT_COUNTER_CAPACITY,
                            params->counter_count);
  }
  iree_hal_amd_gpu_capture_set_t* set = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator,
      sizeof(*set) + params->counter_count * sizeof(set->counters[0]),
      (void**)&set));
  set->host_allocator = host_allocator;
  set->service = service;
  iree_status_t status =
      params->kind == IREE_HAL_CAPTURE_KIND_EXECUTION_TRACE
          ? iree_hal_amd_gpu_capture_set_plan_trace(set, params)
          : iree_hal_amd_gpu_capture_set_plan_counters(set, params);
  // Clocks change the whole device, so nothing else may fail after this.
  if (iree_status_is_ok(status) &&
      (params->flags & IREE_HAL_CAPTURE_SET_FLAG_STABLE_CLOCKS)) {
    status = iree_hal_amd_gpu_capture_service_acquire_clocks(service);
    set->holds_clocks = iree_status_is_ok(status);
  }
  if (iree_status_is_ok(status)) {
    const iree_hal_capture_set_info_t info =
        iree_hal_amd_gpu_capture_set_describe(set, params);
    iree_hal_capture_set_initialize(
        queue_family, &info, &iree_hal_amd_gpu_capture_set_vtable, &set->base);
    *out_capture_set = &set->base;
  } else {
    iree_hal_amd_gpu_capture_set_free(set);
  }
  return status;
}

const iree_hal_amd_gpu_pm4_capture_program_t*
iree_hal_amd_gpu_capture_set_program(
    const iree_hal_capture_set_t* capture_set) {
  return ((const iree_hal_amd_gpu_capture_set_t*)capture_set)->program;
}

static iree_status_t iree_hal_amd_gpu_capture_set_decode(
    const iree_hal_capture_set_t* base, iree_const_byte_span_t result,
    iree_hal_capture_value_t* out_values,
    iree_hal_capture_result_flags_t* out_flags) {
  // Every counter is a 64-bit integer, which is the union's first member.
  static_assert(sizeof(*out_values) == sizeof(uint64_t),
                "decoded counts are written in place");
  bool contended = false;
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_pm4_capture_program_decode(
      iree_hal_amd_gpu_capture_set_program(base), result.data, &out_values->u64,
      &contended));
  if (contended) {
    *out_flags |= IREE_HAL_CAPTURE_RESULT_FLAG_CONTENDED;
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_gpu_capture_set_decode_trace(
    const iree_hal_capture_set_t* base, iree_const_byte_span_t result,
    iree_hal_capture_trace_partition_t* out_partitions,
    iree_hal_capture_result_flags_t* out_flags) {
  const iree_hal_amd_gpu_pm4_capture_program_t* program =
      iree_hal_amd_gpu_capture_set_program(base);
  amdf_gpu_trace_result_t engines[AMDF_GPU_TRACE_LAYOUT_ENGINE_CAPACITY];
  bool contended = false;
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_pm4_capture_program_decode_trace(
      program, result.data, engines, &contended));
  if (contended) {
    *out_flags |= IREE_HAL_CAPTURE_RESULT_FLAG_CONTENDED;
  }
  for (uint32_t i = 0; i < program->trace.engine_count; ++i) {
    const amdf_gpu_trace_result_flags_t flags = engines[i].flags;
    out_partitions[i] = (iree_hal_capture_trace_partition_t){
        .ordinal = program->trace.engines[i].shader_engine,
        .offset = program->trace.engines[i].byte_offset,
        .length = engines[i].byte_length,
        .dropped_count = engines[i].dropped_count,
    };
    if (flags & AMDF_GPU_TRACE_RESULT_FLAG_BUFFER_FULL) {
      out_partitions[i].flags |=
          IREE_HAL_CAPTURE_TRACE_PARTITION_FLAG_TRUNCATED;
    }
    if (!(flags & AMDF_GPU_TRACE_RESULT_FLAG_FINISHED) ||
        (flags & AMDF_GPU_TRACE_RESULT_FLAG_WRITE_ERROR)) {
      out_partitions[i].flags |=
          IREE_HAL_CAPTURE_TRACE_PARTITION_FLAG_INCOMPLETE;
    }
  }
  return iree_ok_status();
}

static const iree_hal_capture_set_vtable_t iree_hal_amd_gpu_capture_set_vtable =
    {
        .destroy = iree_hal_amd_gpu_capture_set_destroy,
        .decode = iree_hal_amd_gpu_capture_set_decode,
        .decode_trace = iree_hal_amd_gpu_capture_set_decode_trace,
};
