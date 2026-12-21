// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Capture intervals implemented with VK_KHR_performance_query.
//
// Every interval is one performance query. The commands that begin and end it
// are recorded into the native command buffer of one submission.
// Implementations may refuse to copy performance query results on the device,
// so the queue reads them on the host once the submission completed and writes
// them to the target before it signals anything that depends on them.

#ifndef IREE_HAL_DRIVER_VULKAN_CAPTURE_H_
#define IREE_HAL_DRIVER_VULKAN_CAPTURE_H_

#include "iree/base/api.h"
#include "iree/base/threading/mutex.h"
#include "iree/hal/api.h"
#include "iree/hal/driver/vulkan/physical_device.h"
#include "iree/hal/driver/vulkan/util/libvulkan.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

//===----------------------------------------------------------------------===//
// Counters
//===----------------------------------------------------------------------===//

// Lists the counters of a native queue family that can be captured, with the
// capacity contract of iree_hal_capture_query_counters. Strings are borrowed
// from |physical_device|.
iree_status_t iree_hal_vulkan_capture_query_counters(
    const iree_hal_vulkan_physical_device_snapshot_t* physical_device,
    uint32_t native_family_index, iree_host_size_t capacity,
    iree_hal_capture_counter_info_t* out_counters, iree_host_size_t* out_count);

//===----------------------------------------------------------------------===//
// iree_hal_vulkan_profiling_lock_t
//===----------------------------------------------------------------------===//

// Shares the one profiling lock a VkDevice can hold between its capture sets.
//
// Vulkan requires the lock from before a command buffer with a performance
// query is recorded until it finished executing. Command buffers and
// submissions retain their capture sets, so holding it for the lifetime of the
// sets covers that. Drivers may pin the clocks of the whole GPU meanwhile. With
// Mesa RADV, some amdgpu kernel versions restore the clocks on release but
// refuse the lock to every other device until this one is destroyed.
typedef struct iree_hal_vulkan_profiling_lock_t {
  // Serializes native acquisition and release.
  iree_slim_mutex_t mutex;
  // Number of capture sets relying on the native lock.
  iree_host_size_t holder_count;
} iree_hal_vulkan_profiling_lock_t;

void iree_hal_vulkan_profiling_lock_initialize(
    iree_hal_vulkan_profiling_lock_t* out_lock);

// Requires that all holders released the lock.
void iree_hal_vulkan_profiling_lock_deinitialize(
    iree_hal_vulkan_profiling_lock_t* lock);

//===----------------------------------------------------------------------===//
// iree_hal_vulkan_capture_set_t
//===----------------------------------------------------------------------===//

// Device state capture sets use. All pointers are borrowed from the logical
// device, which outlives its sets.
typedef struct iree_hal_vulkan_capture_device_t {
  // Dispatch table of the instance that owns |physical_device|.
  const iree_hal_vulkan_instance_syms_t* instance_syms;
  // Dispatch table of |logical_device|.
  const iree_hal_vulkan_device_syms_t* syms;
  // Counters and handle of the physical device.
  const iree_hal_vulkan_physical_device_snapshot_t* physical_device;
  // Device that creates query pools and holds the profiling lock.
  VkDevice logical_device;
  // Profiling lock of |logical_device|.
  iree_hal_vulkan_profiling_lock_t* profiling_lock;
  // Whether one command buffer may use query pools of different sets.
  bool allows_multiple_pools;
} iree_hal_vulkan_capture_device_t;

// Creates a set for |queue_family|, whose native index is
// |native_family_index|, with the contract of iree_hal_capture_set_create.
// Waits a bounded time for another holder of the profiling lock.
iree_status_t iree_hal_vulkan_capture_set_create(
    const iree_hal_vulkan_capture_device_t* device,
    const iree_hal_queue_family_t* queue_family, uint32_t native_family_index,
    const iree_hal_capture_set_params_t* params,
    iree_allocator_t host_allocator, iree_hal_capture_set_t** out_capture_set);

// Returns true if a command buffer that records |capture_set| may also record
// other sets.
bool iree_hal_vulkan_capture_set_allows_multiple_pools(
    const iree_hal_capture_set_t* capture_set);

//===----------------------------------------------------------------------===//
// iree_hal_vulkan_capture_batch_t
//===----------------------------------------------------------------------===//

// Queries and result targets of one submission.
//
// Queries are leased from the recorded sets for the batch's lifetime. The
// submission keeps the sets and target buffers alive for as long as the batch
// exists. Not thread-safe.
typedef struct iree_hal_vulkan_capture_batch_t iree_hal_vulkan_capture_batch_t;

// Creates a batch that can record up to |interval_capacity| intervals.
iree_status_t iree_hal_vulkan_capture_batch_create(
    uint32_t interval_capacity, iree_allocator_t host_allocator,
    iree_hal_vulkan_capture_batch_t** out_batch);

// Returns the queries to their sets. |batch| may be NULL. No submitted command
// may still use them.
void iree_hal_vulkan_capture_batch_destroy(
    iree_hal_vulkan_capture_batch_t* batch);

// Records the start of an interval of |capture_set| whose result belongs at
// |target_ref|, which is resolved and host-writable. With a NULL buffer the
// interval orders the commands around it but captures nothing.
iree_status_t iree_hal_vulkan_capture_batch_record_begin(
    iree_hal_vulkan_capture_batch_t* batch,
    const iree_hal_vulkan_device_syms_t* syms, VkCommandBuffer command_buffer,
    iree_hal_capture_set_t* capture_set, iree_hal_buffer_ref_t target_ref);

// Records the end of the interval begun last.
void iree_hal_vulkan_capture_batch_record_end(
    iree_hal_vulkan_capture_batch_t* batch,
    const iree_hal_vulkan_device_syms_t* syms, VkCommandBuffer command_buffer);

// Reads every captured interval and writes its result to its target. Requires
// that the recorded commands completed successfully.
iree_status_t iree_hal_vulkan_capture_batch_deliver(
    iree_hal_vulkan_capture_batch_t* batch);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_VULKAN_CAPTURE_H_
