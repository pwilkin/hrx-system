// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/gpu/umd/profiling.h"

#include <errno.h>
#include <sys/ioctl.h>

#include "drm/amdgpu_drm.h"
#include "libamdf/src/gpu/umd/kfd/device.h"
#include "libamdf/src/platform/linux/file.h"

amdf_status_t amdf_gpu_umd_device_query_shader_topology(
    amdf_gpu_umd_device_t* device,
    amdf_gpu_umd_shader_topology_t* out_topology) {
  struct drm_amdgpu_info_device info = {0};
  struct drm_amdgpu_info query = {
      .return_pointer = (uintptr_t)&info,
      .return_size = sizeof(info),
      .query = AMDGPU_INFO_DEV_INFO,
  };
  if (ioctl(device->render_descriptor, DRM_IOCTL_AMDGPU_INFO, &query) != 0) {
    return amdf_linux_error(errno);
  }
  if (info.num_shader_engines == 0 ||
      info.num_shader_engines > AMDF_GPU_UMD_SHADER_ENGINE_CAPACITY ||
      info.num_shader_arrays_per_engine == 0 ||
      info.num_shader_arrays_per_engine > AMDF_GPU_UMD_SHADER_ARRAY_CAPACITY) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  amdf_gpu_umd_shader_topology_t topology = {
      .shader_engine_count = info.num_shader_engines,
      .shader_array_count = info.num_shader_arrays_per_engine,
  };
  // The native 4x4 mask stores engines 4 to 7 behind the arrays of engines 0
  // to 3.
  for (uint32_t engine = 0; engine < topology.shader_engine_count; ++engine) {
    for (uint32_t array = 0; array < topology.shader_array_count; ++array) {
      topology.compute_unit_masks[engine][array] =
          info.cu_bitmap[engine % 4]
                        [array + (engine / 4) * topology.shader_array_count];
    }
  }
  *out_topology = topology;
  return AMDF_STATUS_OK;
}

amdf_status_t amdf_gpu_umd_clock_lease_acquire(
    amdf_gpu_umd_device_t* device, amdf_gpu_umd_clock_lease_t* out_lease) {
  union drm_amdgpu_ctx context = {
      .in = {.op = AMDGPU_CTX_OP_ALLOC_CTX},
  };
  if (ioctl(device->render_descriptor, DRM_IOCTL_AMDGPU_CTX, &context) != 0) {
    return amdf_linux_error(errno);
  }
  amdf_gpu_umd_clock_lease_t lease = {
      .context_id = context.out.alloc.ctx_id,
  };
  // Every profiling state turns off clock and power gating. The standard one
  // runs far below the clocks of ordinary work.
  union drm_amdgpu_ctx request = {
      .in = {.op = AMDGPU_CTX_OP_SET_STABLE_PSTATE,
             .flags = AMDGPU_CTX_STABLE_PSTATE_PEAK,
             .ctx_id = lease.context_id},
  };
  if (ioctl(device->render_descriptor, DRM_IOCTL_AMDGPU_CTX, &request) != 0) {
    const amdf_status_t status = amdf_linux_error(errno);
    // The context carries no request; its release cannot affect the policy. The
    // render file reclaims it when this release fails too.
    (void)amdf_gpu_umd_clock_lease_release(device, &lease);
    return status;
  }
  *out_lease = lease;
  return AMDF_STATUS_OK;
}

amdf_status_t amdf_gpu_umd_clock_lease_release(
    amdf_gpu_umd_device_t* device, amdf_gpu_umd_clock_lease_t* lease) {
  // Releasing the owning context restores the saved policy. Requesting the NONE
  // state would change the clocks and leave the context as their owner.
  union drm_amdgpu_ctx context = {
      .in = {.op = AMDGPU_CTX_OP_FREE_CTX, .ctx_id = lease->context_id},
  };
  return ioctl(device->render_descriptor, DRM_IOCTL_AMDGPU_CTX, &context) == 0
             ? AMDF_STATUS_OK
             : amdf_linux_error(errno);
}
