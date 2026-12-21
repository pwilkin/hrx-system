// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/gpu/profiling.h"

#include "libamdf/src/allocator.h"
#include "libamdf/src/device.h"
#include "libamdf/src/endpoint.h"
#include "libamdf/src/gpu/counter_layout.h"
#include "libamdf/src/gpu/device.h"
#include "libamdf/src/gpu/endpoint_profile.h"
#include "libamdf/src/gpu/trace_layout.h"
#include "libamdf/src/gpu/umd/profiling.h"
#include "libamdf/src/structure.h"

struct amdf_gpu_clock_lease_t {
  // Allocator copied for this resource's metadata.
  amdf_allocator_t host_allocator;
  // Native parent guarded until the lease is destroyed.
  amdf_device_t* device;
  // Native request held on the device.
  amdf_gpu_umd_clock_lease_t umd;
};

// Resolves the register-table key and the live shader population.
static amdf_status_t amdf_gpu_profiling_query_target(
    amdf_device_t* device, amdf_gpu_counter_target_t* out_target,
    amdf_gpu_umd_shader_topology_t* out_topology) {
  if (device == NULL) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  if (!amdf_device_is_engine(device, AMDF_ENGINE_KIND_GPU)) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  const void* profile = NULL;
  const amdf_status_t status = amdf_endpoint_query_engine_profile(
      device->endpoint, AMDF_ENGINE_KIND_GPU, &profile);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  const amdf_gpu_endpoint_info_t* info = amdf_gpu_endpoint_profile_get_info(
      (const amdf_gpu_endpoint_profile_t*)profile);
  *out_target = (amdf_gpu_counter_target_t){
      .major = info->gfx_ip.major,
      .minor = info->gfx_ip.minor,
      .stepping = info->gfx_ip.stepping,
  };
  return amdf_gpu_device_get_umd_api(device)->device_query_shader_topology(
      amdf_gpu_device_get_umd(device), out_topology);
}

static amdf_status_t AMDF_CALL amdf_gpu_device_enumerate_counters(
    amdf_device_t* device, uint32_t capacity,
    amdf_gpu_counter_info_t* out_infos, uint32_t* out_count) {
  if (out_count == NULL || (capacity != 0 && out_infos == NULL)) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  amdf_gpu_counter_target_t target;
  amdf_gpu_umd_shader_topology_t topology;
  const amdf_status_t status =
      amdf_gpu_profiling_query_target(device, &target, &topology);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  return amdf_gpu_counter_catalog_enumerate(target, &topology, capacity,
                                            out_infos, out_count);
}

static amdf_status_t AMDF_CALL amdf_gpu_device_query_counter_layout(
    amdf_device_t* device, uint32_t counter_count,
    const amdf_gpu_counter_id_t* counter_ids,
    amdf_gpu_counter_layout_t* out_layout) {
  amdf_status_t status = amdf_structure_validate_output(
      out_layout, AMDF_STRUCTURE_TYPE_GPU_COUNTER_LAYOUT,
      (uint32_t)sizeof(amdf_gpu_counter_layout_t));
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  amdf_gpu_counter_target_t target;
  amdf_gpu_umd_shader_topology_t topology;
  status = amdf_gpu_profiling_query_target(device, &target, &topology);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  return amdf_gpu_counter_layout_initialize(target, &topology, counter_count,
                                            counter_ids, out_layout);
}

static amdf_status_t AMDF_CALL amdf_gpu_device_query_trace_layout(
    amdf_device_t* device, const amdf_gpu_trace_selection_t* selection,
    amdf_gpu_trace_layout_t* out_layout) {
  amdf_status_t status = amdf_structure_validate_input(
      selection, AMDF_STRUCTURE_TYPE_GPU_TRACE_SELECTION,
      (uint32_t)sizeof(amdf_gpu_trace_selection_t));
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  status = amdf_structure_validate_output(
      out_layout, AMDF_STRUCTURE_TYPE_GPU_TRACE_LAYOUT,
      (uint32_t)sizeof(amdf_gpu_trace_layout_t));
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  amdf_gpu_counter_target_t target;
  amdf_gpu_umd_shader_topology_t topology;
  status = amdf_gpu_profiling_query_target(device, &target, &topology);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  return amdf_gpu_trace_layout_initialize(target, &topology, selection,
                                          out_layout);
}

static amdf_status_t AMDF_CALL amdf_gpu_clock_lease_create(
    amdf_device_t* device, amdf_gpu_clock_lease_t** out_lease) {
  if (device == NULL || out_lease == NULL) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  if (!amdf_device_is_engine(device, AMDF_ENGINE_KIND_GPU)) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  const amdf_allocator_t host_allocator = device->host_allocator;
  amdf_gpu_clock_lease_t* lease = NULL;
  amdf_status_t status =
      amdf_calloc(host_allocator, sizeof(*lease),
                  amdf_alignof(amdf_gpu_clock_lease_t), (void**)&lease);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  lease->host_allocator = host_allocator;
  lease->device = device;
  status = amdf_device_register_child(device);
  if (!amdf_status_is_ok(status)) {
    amdf_free(host_allocator, lease);
    return status;
  }
  status = amdf_gpu_device_get_umd_api(device)->clock_lease_acquire(
      amdf_gpu_device_get_umd(device), &lease->umd);
  if (!amdf_status_is_ok(status)) {
    amdf_device_unregister_child(device);
    amdf_free(host_allocator, lease);
    return status;
  }
  *out_lease = lease;
  return AMDF_STATUS_OK;
}

static amdf_status_t AMDF_CALL
amdf_gpu_clock_lease_destroy(amdf_gpu_clock_lease_t* lease) {
  if (lease == NULL) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  const amdf_status_t status =
      amdf_gpu_device_get_umd_api(lease->device)
          ->clock_lease_release(amdf_gpu_device_get_umd(lease->device),
                                &lease->umd);
  if (amdf_status_is_ok(status)) {
    amdf_device_unregister_child(lease->device);
    amdf_free(lease->host_allocator, lease);
  }
  return status;
}

static const amdf_gpu_profiling_api_t amdf_gpu_profiling_api_v1 = {
    .structure_size =
        offsetof(amdf_gpu_profiling_api_t, device_query_trace_layout),
    .extension_version = AMDF_GPU_PROFILING_EXTENSION_VERSION_1,
    .device_enumerate_counters = amdf_gpu_device_enumerate_counters,
    .device_query_counter_layout = amdf_gpu_device_query_counter_layout,
    .counter_layout_encode = amdf_gpu_counter_layout_encode,
    .counter_layout_query_relocations =
        amdf_gpu_counter_layout_query_relocations,
    .counter_layout_decode = amdf_gpu_counter_layout_decode,
    .clock_lease_create = amdf_gpu_clock_lease_create,
    .clock_lease_destroy = amdf_gpu_clock_lease_destroy,
};

static const amdf_gpu_profiling_api_t amdf_gpu_profiling_api_v2 = {
    .structure_size = sizeof(amdf_gpu_profiling_api_t),
    .extension_version = AMDF_GPU_PROFILING_EXTENSION_VERSION_2,
    .device_enumerate_counters = amdf_gpu_device_enumerate_counters,
    .device_query_counter_layout = amdf_gpu_device_query_counter_layout,
    .counter_layout_encode = amdf_gpu_counter_layout_encode,
    .counter_layout_query_relocations =
        amdf_gpu_counter_layout_query_relocations,
    .counter_layout_decode = amdf_gpu_counter_layout_decode,
    .clock_lease_create = amdf_gpu_clock_lease_create,
    .clock_lease_destroy = amdf_gpu_clock_lease_destroy,
    .device_query_trace_layout = amdf_gpu_device_query_trace_layout,
    .trace_layout_encode = amdf_gpu_trace_layout_encode,
    .trace_layout_query_relocations = amdf_gpu_trace_layout_query_relocations,
    .trace_layout_decode = amdf_gpu_trace_layout_decode,
};

amdf_status_t amdf_gpu_profiling_extension_query(
    uint32_t minimum_version, uint32_t maximum_version,
    const void** out_extension_api) {
  if (minimum_version <= AMDF_GPU_PROFILING_EXTENSION_VERSION_2 &&
      maximum_version >= AMDF_GPU_PROFILING_EXTENSION_VERSION_2) {
    *out_extension_api = &amdf_gpu_profiling_api_v2;
    return AMDF_STATUS_OK;
  }
  if (minimum_version <= AMDF_GPU_PROFILING_EXTENSION_VERSION_1 &&
      maximum_version >= AMDF_GPU_PROFILING_EXTENSION_VERSION_1) {
    *out_extension_api = &amdf_gpu_profiling_api_v1;
    return AMDF_STATUS_OK;
  }
  return amdf_make_api_status(AMDF_STATUS_CODE_VERSION_MISMATCH);
}
