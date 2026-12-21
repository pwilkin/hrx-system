// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/gpu/umd/dxg/api.h"

// The DXG providers have no qualified source for harvested shader topology or
// for the display driver's profiling clock state.
amdf_status_t amdf_gpu_dxg_device_query_shader_topology(
    amdf_gpu_umd_device_t* device,
    amdf_gpu_umd_shader_topology_t* out_topology) {
  (void)device;
  (void)out_topology;
  return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
}

amdf_status_t amdf_gpu_dxg_clock_lease_acquire(
    amdf_gpu_umd_device_t* device, amdf_gpu_umd_clock_lease_t* out_lease) {
  (void)device;
  (void)out_lease;
  return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
}

amdf_status_t amdf_gpu_dxg_clock_lease_release(
    amdf_gpu_umd_device_t* device, amdf_gpu_umd_clock_lease_t* lease) {
  (void)device;
  (void)lease;
  return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
}
