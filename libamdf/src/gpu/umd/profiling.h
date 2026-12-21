// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef AMDF_SRC_GPU_UMD_PROFILING_H_
#define AMDF_SRC_GPU_UMD_PROFILING_H_

#include "libamdf/src/gpu/umd/device.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
  // Shader engines addressable by the native topology record.
  AMDF_GPU_UMD_SHADER_ENGINE_CAPACITY = 8,
  // Shader arrays per engine addressable by the native topology record.
  AMDF_GPU_UMD_SHADER_ARRAY_CAPACITY = 2,
};

// Physical shader population of one device after harvesting.
typedef struct amdf_gpu_umd_shader_topology_t {
  // Shader engines present.
  uint32_t shader_engine_count;
  // Shader arrays in each engine.
  uint32_t shader_array_count;
  // Active compute units, one bit per physical unit index. A workgroup
  // processor is the pair of units 2n and 2n + 1.
  uint32_t compute_unit_masks[AMDF_GPU_UMD_SHADER_ENGINE_CAPACITY]
                             [AMDF_GPU_UMD_SHADER_ARRAY_CAPACITY];
} amdf_gpu_umd_shader_topology_t;

// Native identity of one stable-clock request.
typedef struct amdf_gpu_umd_clock_lease_t {
  // DRM context carrying the request on the device's render descriptor.
  uint32_t context_id;
} amdf_gpu_umd_clock_lease_t;

amdf_status_t amdf_gpu_umd_device_query_shader_topology(
    amdf_gpu_umd_device_t* device,
    amdf_gpu_umd_shader_topology_t* out_topology);

amdf_status_t amdf_gpu_umd_clock_lease_acquire(
    amdf_gpu_umd_device_t* device, amdf_gpu_umd_clock_lease_t* out_lease);

amdf_status_t amdf_gpu_umd_clock_lease_release(
    amdf_gpu_umd_device_t* device, amdf_gpu_umd_clock_lease_t* lease);

#ifdef __cplusplus
}  // extern "C"
#endif
#endif  // AMDF_SRC_GPU_UMD_PROFILING_H_
