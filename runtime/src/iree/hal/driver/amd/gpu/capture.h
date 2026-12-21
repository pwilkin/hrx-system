// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_AMD_GPU_CAPTURE_H_
#define IREE_HAL_DRIVER_AMD_GPU_CAPTURE_H_

#include "amdf/gpu_profiling.h"
#include "iree/base/api.h"
#include "iree/base/threading/mutex.h"
#include "iree/hal/api.h"
#include "iree/hal/driver/amd/fabric/memory.h"
#include "iree/hal/driver/amd/gpu/context.h"
#include "iree/hal/driver/amd/gpu/queue/pm4/capture.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Device state shared by every capture set.
//
// Construction only negotiates the native table. The ownership range is
// allocated by the first set and stays until the device is destroyed. The
// stable-clock lease exists while at least one set asked for it. Ordinary
// submission never reads this state.
typedef struct iree_hal_amd_gpu_capture_service_t {
  // Borrowed native owner, which outlives the service.
  iree_hal_amd_gpu_context_t* context;
  // Borrowed table, or NULL when the provider lacks the extension.
  const amdf_gpu_profiling_api_t* api;
  // Borrowed placement for the ownership range.
  const iree_hal_amd_fabric_memory_options_t* control;
  // Serializes the fields below. Never held while recording or submitting.
  iree_slim_mutex_t mutex;
  // Backing of the ownership range; empty before the first set.
  iree_hal_amd_fabric_memory_t ownership;
  // Device address of the ownership range, or zero before the first set.
  uint64_t ownership_address;
  // Native lease held for |clock_user_count| sets, or NULL.
  amdf_gpu_clock_lease_t* clock_lease;
  // Number of live sets that asked for stable clocks.
  uint32_t clock_user_count;
} iree_hal_amd_gpu_capture_service_t;

// Negotiates the native extension. |control| is borrowed for the service's
// lifetime and needs GPU write access. Absence of the extension is not an
// error; it leaves captures unavailable.
void iree_hal_amd_gpu_capture_service_initialize(
    iree_hal_amd_gpu_context_t* context,
    const iree_hal_amd_fabric_memory_options_t* control,
    iree_hal_amd_gpu_capture_service_t* out_service);

// Releases native state after every capture set and queue is gone. Returns
// false if the clock lease could not be destroyed, in which case the native
// device must stay open. The failure has been reported.
bool iree_hal_amd_gpu_capture_service_deinitialize(
    iree_hal_amd_gpu_capture_service_t* service);

// Returns whether the device has counters that PM4 queues can sample.
bool iree_hal_amd_gpu_capture_service_is_available(
    const iree_hal_amd_gpu_capture_service_t* service);

// Implements iree_hal_capture_query_counters.
iree_status_t iree_hal_amd_gpu_capture_service_query_counters(
    iree_hal_amd_gpu_capture_service_t* service, iree_host_size_t capacity,
    iree_hal_capture_counter_info_t* out_counters, iree_host_size_t* out_count);

// Implements iree_hal_capture_set_create. The service outlives the set.
//
// Execution traces are AMD thread traces in `amdgpu_att` format, one partition
// for each shader engine. The hardware traces one SIMD of one workgroup
// processor in each engine's first shader array. The selections are:
//
//   * `shader_engine_mask`: engines to trace, one bit per index. Default all
//     that have the processor.
//   * `workgroup_processor`: physical index. Default is the first active one of
//     each engine.
//   * `simd`: index within the processor. Default 0.
//
// Values are decimal, or hexadecimal after `0x`.
//
// The end of a trace waits on its queue for the trace hardware, which all
// queues share. An application must not let trace intervals of two queues of
// one device overlap, nor run its own while a profiling session traces another
// queue: the wait has no limit.
iree_status_t iree_hal_amd_gpu_capture_set_create(
    iree_hal_amd_gpu_capture_service_t* service,
    const iree_hal_queue_family_t* queue_family,
    const iree_hal_capture_set_params_t* params,
    iree_allocator_t host_allocator, iree_hal_capture_set_t** out_capture_set);

// Returns the packets recorded for |capture_set|, which was created above.
const iree_hal_amd_gpu_pm4_capture_program_t*
iree_hal_amd_gpu_capture_set_program(const iree_hal_capture_set_t* capture_set);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_AMD_GPU_CAPTURE_H_
