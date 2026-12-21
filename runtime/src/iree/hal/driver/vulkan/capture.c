// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/vulkan/capture.h"

#include <string.h>

//===----------------------------------------------------------------------===//
// Counters
//===----------------------------------------------------------------------===//

// What a driver-defined counter is known to measure beyond its enumeration.
typedef struct iree_hal_vulkan_capture_known_counter_t {
  // Last four bytes of the counter's RADV UUID as a little-endian integer.
  uint32_t radv_id;
  // Portable meaning.
  iree_hal_capture_metric_t metric;
  // Unit of the values.
  iree_hal_capture_unit_t unit;
  // Name that must match as well.
  iree_string_view_t name;
} iree_hal_vulkan_capture_known_counter_t;

// Counters of the Mesa RADV driver.
//
// Vulkan has no portable counter identity: names are free text and a UUID only
// identifies a counter within its driver. RADV composes its UUIDs from its name
// and a fixed number per counter.
//
// Its instruction counters have no portable metric because they are not exact:
// on gfx11.5 a dispatch of a single wave mostly reads as no instructions.
static const iree_hal_vulkan_capture_known_counter_t
    iree_hal_vulkan_capture_radv_counters[] = {
        {1, IREE_HAL_CAPTURE_METRIC_SUBGROUPS, IREE_HAL_CAPTURE_UNIT_COUNT,
         IREE_SVL("Waves")},
        // RADV reports these as bytes but computes a percentage.
        {14, IREE_HAL_CAPTURE_METRIC_NATIVE, IREE_HAL_CAPTURE_UNIT_PERCENTAGE,
         IREE_SVL("L0 cache hit ratio")},
        {15, IREE_HAL_CAPTURE_METRIC_NATIVE, IREE_HAL_CAPTURE_UNIT_PERCENTAGE,
         IREE_SVL("L1 cache hit ratio")},
        {16, IREE_HAL_CAPTURE_METRIC_NATIVE, IREE_HAL_CAPTURE_UNIT_PERCENTAGE,
         IREE_SVL("L2 cache hit ratio")},
};

// Returns what is known about a counter or NULL.
static const iree_hal_vulkan_capture_known_counter_t*
iree_hal_vulkan_capture_lookup_known_counter(
    VkDriverId driver_id, const VkPerformanceCounterKHR* counter,
    iree_string_view_t name) {
  static const uint8_t radv_uuid_prefix[12] = {'R', 'A', 'D', 'V'};
  if (driver_id != VK_DRIVER_ID_MESA_RADV ||
      memcmp(counter->uuid, radv_uuid_prefix, sizeof(radv_uuid_prefix)) != 0) {
    return NULL;
  }
  const uint32_t radv_id =
      iree_unaligned_load_le_u32(&counter->uuid[sizeof(radv_uuid_prefix)]);
  for (iree_host_size_t i = 0;
       i < IREE_ARRAYSIZE(iree_hal_vulkan_capture_radv_counters); ++i) {
    const iree_hal_vulkan_capture_known_counter_t* known =
        &iree_hal_vulkan_capture_radv_counters[i];
    if (known->radv_id == radv_id &&
        iree_string_view_equal(known->name, name)) {
      return known;
    }
  }
  return NULL;
}

static iree_hal_capture_unit_t iree_hal_vulkan_capture_unit(
    VkPerformanceCounterUnitKHR unit) {
  switch (unit) {
    case VK_PERFORMANCE_COUNTER_UNIT_PERCENTAGE_KHR:
      return IREE_HAL_CAPTURE_UNIT_PERCENTAGE;
    case VK_PERFORMANCE_COUNTER_UNIT_NANOSECONDS_KHR:
      return IREE_HAL_CAPTURE_UNIT_NANOSECONDS;
    case VK_PERFORMANCE_COUNTER_UNIT_BYTES_KHR:
      return IREE_HAL_CAPTURE_UNIT_BYTES;
    case VK_PERFORMANCE_COUNTER_UNIT_BYTES_PER_SECOND_KHR:
      return IREE_HAL_CAPTURE_UNIT_BYTES_PER_SECOND;
    case VK_PERFORMANCE_COUNTER_UNIT_CYCLES_KHR:
      return IREE_HAL_CAPTURE_UNIT_CYCLES;
    default:
      return IREE_HAL_CAPTURE_UNIT_NATIVE;
  }
}

static iree_hal_capture_value_type_t iree_hal_vulkan_capture_value_type(
    VkPerformanceCounterStorageKHR storage) {
  switch (storage) {
    case VK_PERFORMANCE_COUNTER_STORAGE_UINT32_KHR:
    case VK_PERFORMANCE_COUNTER_STORAGE_UINT64_KHR:
      return IREE_HAL_CAPTURE_VALUE_TYPE_UINT64;
    default:
      // The HAL has no signed type.
      return IREE_HAL_CAPTURE_VALUE_TYPE_FLOAT64;
  }
}

// Widens a native result to the type iree_hal_vulkan_capture_value_type gives.
static iree_hal_capture_value_t iree_hal_vulkan_capture_convert_value(
    VkPerformanceCounterStorageKHR storage,
    VkPerformanceCounterResultKHR result) {
  iree_hal_capture_value_t value = {0};
  switch (storage) {
    case VK_PERFORMANCE_COUNTER_STORAGE_INT32_KHR:
      value.f64 = (double)result.int32;
      break;
    case VK_PERFORMANCE_COUNTER_STORAGE_INT64_KHR:
      value.f64 = (double)result.int64;
      break;
    case VK_PERFORMANCE_COUNTER_STORAGE_UINT32_KHR:
      value.u64 = result.uint32;
      break;
    case VK_PERFORMANCE_COUNTER_STORAGE_UINT64_KHR:
      value.u64 = result.uint64;
      break;
    case VK_PERFORMANCE_COUNTER_STORAGE_FLOAT32_KHR:
      value.f64 = (double)result.float32;
      break;
    default:
      value.f64 = result.float64;
      break;
  }
  return value;
}

#define IREE_HAL_VULKAN_CAPTURE_HASH_BASIS UINT64_C(0xcbf29ce484222325)

// Extends an FNV-1a hash.
static uint64_t iree_hal_vulkan_capture_hash(uint64_t hash, const void* data,
                                             iree_host_size_t length) {
  const uint8_t* bytes = (const uint8_t*)data;
  for (iree_host_size_t i = 0; i < length; ++i) {
    hash = (hash ^ bytes[i]) * UINT64_C(0x100000001b3);
  }
  return hash;
}

// Identifies a counter by its UUID, which unlike its index does not depend on
// what else the driver enumerates.
static iree_hal_capture_counter_id_t iree_hal_vulkan_capture_counter_id(
    const VkPerformanceCounterKHR* counter) {
  return iree_hal_vulkan_capture_hash(IREE_HAL_VULKAN_CAPTURE_HASH_BASIS,
                                      counter->uuid, sizeof(counter->uuid));
}

static iree_hal_capture_counter_info_t iree_hal_vulkan_capture_counter_info(
    VkDriverId driver_id, const VkPerformanceCounterKHR* counter,
    const VkPerformanceCounterDescriptionKHR* description) {
  iree_hal_capture_counter_info_t info = {
      .id = iree_hal_vulkan_capture_counter_id(counter),
      .metric = IREE_HAL_CAPTURE_METRIC_NATIVE,
      .unit = iree_hal_vulkan_capture_unit(counter->unit),
      .value_type = iree_hal_vulkan_capture_value_type(counter->storage),
      .instance = IREE_HAL_CAPTURE_INSTANCE_DEVICE,
      .attribution = IREE_HAL_CAPTURE_ATTRIBUTION_DEVICE,
      .flags = IREE_HAL_CAPTURE_COUNTER_FLAG_NONE,
      .value_count = 1,
      .name = iree_make_cstring_view(description->name),
      .group = iree_make_cstring_view(description->category),
      .description = iree_make_cstring_view(description->description),
  };
  const iree_hal_vulkan_capture_known_counter_t* known =
      iree_hal_vulkan_capture_lookup_known_counter(driver_id, counter,
                                                   info.name);
  if (known) {
    info.metric = known->metric;
    info.unit = known->unit;
  }
  return info;
}

iree_status_t iree_hal_vulkan_capture_query_counters(
    const iree_hal_vulkan_physical_device_snapshot_t* physical_device,
    uint32_t native_family_index, iree_host_size_t capacity,
    iree_hal_capture_counter_info_t* out_counters,
    iree_host_size_t* out_count) {
  const iree_hal_vulkan_performance_counter_list_t* list =
      &physical_device->performance_counters[native_family_index];
  iree_host_size_t count = 0;
  for (uint32_t i = 0; i < list->count; ++i) {
    if (!iree_hal_vulkan_performance_counter_has_command_scope(
            &list->counters[i])) {
      continue;
    }
    if (count < capacity) {
      out_counters[count] = iree_hal_vulkan_capture_counter_info(
          physical_device->driver_properties.driverID, &list->counters[i],
          &list->descriptions[i]);
    }
    ++count;
  }
  *out_count = count;
  return count <= capacity ? iree_ok_status()
                           : iree_status_from_code(IREE_STATUS_OUT_OF_RANGE);
}

//===----------------------------------------------------------------------===//
// iree_hal_vulkan_profiling_lock_t
//===----------------------------------------------------------------------===//

// Longest wait for another holder to give the profiling lock up.
#define IREE_HAL_VULKAN_PROFILING_LOCK_TIMEOUT_NS (100 * 1000000ull)

void iree_hal_vulkan_profiling_lock_initialize(
    iree_hal_vulkan_profiling_lock_t* out_lock) {
  iree_slim_mutex_initialize(&out_lock->mutex);
  out_lock->holder_count = 0;
}

void iree_hal_vulkan_profiling_lock_deinitialize(
    iree_hal_vulkan_profiling_lock_t* lock) {
  IREE_ASSERT(!lock->holder_count,
              "capture sets must be released before their device");
  iree_slim_mutex_deinitialize(&lock->mutex);
}

static iree_status_t iree_hal_vulkan_profiling_lock_acquire(
    const iree_hal_vulkan_capture_device_t* device) {
  iree_hal_vulkan_profiling_lock_t* lock = device->profiling_lock;
  iree_status_t status = iree_ok_status();
  iree_slim_mutex_lock(&lock->mutex);
  if (lock->holder_count == 0) {
    const VkAcquireProfilingLockInfoKHR acquire_info = {
        .sType = VK_STRUCTURE_TYPE_ACQUIRE_PROFILING_LOCK_INFO_KHR,
        .timeout = IREE_HAL_VULKAN_PROFILING_LOCK_TIMEOUT_NS,
    };
    const VkResult result = iree_vkAcquireProfilingLockKHR_raw(
        device->syms, device->logical_device, &acquire_info);
    if (result == VK_TIMEOUT || result == VK_ERROR_UNKNOWN) {
      // RADV does not wait. It returns the unknown error when the kernel
      // refuses it the profiling clocks another process holds.
      status = iree_make_status(
          IREE_STATUS_UNAVAILABLE,
          "Vulkan profiling lock is not available; another process may be "
          "profiling the device");
    } else {
      status = iree_status_from_vk_result(__FILE__, __LINE__, result,
                                          "vkAcquireProfilingLockKHR");
    }
  }
  if (iree_status_is_ok(status)) {
    ++lock->holder_count;
  }
  iree_slim_mutex_unlock(&lock->mutex);
  return status;
}

static void iree_hal_vulkan_profiling_lock_release(
    const iree_hal_vulkan_capture_device_t* device) {
  iree_hal_vulkan_profiling_lock_t* lock = device->profiling_lock;
  iree_slim_mutex_lock(&lock->mutex);
  IREE_ASSERT(lock->holder_count);
  if (--lock->holder_count == 0) {
    iree_vkReleaseProfilingLockKHR(IREE_VULKAN_DEVICE(device->syms),
                                   device->logical_device);
  }
  iree_slim_mutex_unlock(&lock->mutex);
}

//===----------------------------------------------------------------------===//
// iree_hal_vulkan_capture_set_t
//===----------------------------------------------------------------------===//

typedef struct iree_hal_vulkan_capture_set_t iree_hal_vulkan_capture_set_t;

// Queries of one capture set, used by one submission at a time.
typedef struct iree_hal_vulkan_capture_pool_t {
  // Next pool that is idle in the set or used by the same batch.
  struct iree_hal_vulkan_capture_pool_t* next;
  // Set that owns the pool.
  iree_hal_vulkan_capture_set_t* capture_set;
  // Native pool with one query per interval.
  VkQueryPool handle;
  // Number of queries in the pool.
  uint32_t query_capacity;
  // Number of queries recorded since the pool was leased.
  uint32_t query_count;
} iree_hal_vulkan_capture_pool_t;

struct iree_hal_vulkan_capture_set_t {
  // HAL capture set. Must be at offset zero.
  iree_hal_capture_set_t base;
  // Allocator the set and its pools came from.
  iree_allocator_t host_allocator;
  // Device state borrowed from the logical device.
  iree_hal_vulkan_capture_device_t device;
  // Queue family whose command buffers can use the pools.
  uint32_t native_family_index;
  // First word of every result. Never zero and different for sets that select
  // other counters, so that foreign and cleared storage does not decode.
  uint64_t signature;
  // Placement of each selected counter's value. Trailing storage.
  iree_hal_capture_set_counter_t* counters;
  // Native index of each selected counter. Trailing storage.
  uint32_t* native_indices;
  // Native value type of each selected counter. Trailing storage.
  VkPerformanceCounterStorageKHR* storages;
  // Guards |idle_pools|.
  iree_slim_mutex_t pool_mutex;
  // Pools no batch uses.
  iree_hal_vulkan_capture_pool_t* idle_pools;
};

static const iree_hal_capture_set_vtable_t iree_hal_vulkan_capture_set_vtable;

static iree_hal_vulkan_capture_set_t* iree_hal_vulkan_capture_set_cast(
    iree_hal_capture_set_t* base_value) {
  IREE_HAL_ASSERT_TYPE(base_value, &iree_hal_vulkan_capture_set_vtable);
  return (iree_hal_vulkan_capture_set_t*)base_value;
}

static const iree_hal_vulkan_capture_set_t*
iree_hal_vulkan_capture_set_const_cast(
    const iree_hal_capture_set_t* base_value) {
  IREE_HAL_ASSERT_TYPE(base_value, &iree_hal_vulkan_capture_set_vtable);
  return (const iree_hal_vulkan_capture_set_t*)base_value;
}

// Fills the counter arrays of |capture_set| from the requested identifiers.
static iree_status_t iree_hal_vulkan_capture_set_select_counters(
    iree_hal_vulkan_capture_set_t* capture_set,
    const iree_hal_capture_set_params_t* params) {
  const iree_hal_vulkan_performance_counter_list_t* list =
      &capture_set->device.physical_device
           ->performance_counters[capture_set->native_family_index];
  for (iree_host_size_t i = 0; i < params->counter_count; ++i) {
    uint32_t native_index = 0;
    while (native_index < list->count &&
           !(iree_hal_vulkan_performance_counter_has_command_scope(
                 &list->counters[native_index]) &&
             iree_hal_vulkan_capture_counter_id(
                 &list->counters[native_index]) == params->counter_ids[i])) {
      ++native_index;
    }
    if (native_index == list->count) {
      return iree_make_status(
          IREE_STATUS_NOT_FOUND,
          "Vulkan queue family %u has no counter 0x%016" PRIx64,
          capture_set->native_family_index, params->counter_ids[i]);
    }
    capture_set->counters[i] = (iree_hal_capture_set_counter_t){
        .id = params->counter_ids[i],
        .value_offset = (uint32_t)i,
        .value_count = 1,
    };
    capture_set->native_indices[i] = native_index;
    capture_set->storages[i] = list->counters[native_index].storage;
  }
  return iree_ok_status();
}

static VkQueryPoolPerformanceCreateInfoKHR
iree_hal_vulkan_capture_set_performance_create_info(
    const iree_hal_vulkan_capture_set_t* capture_set) {
  return (VkQueryPoolPerformanceCreateInfoKHR){
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_PERFORMANCE_CREATE_INFO_KHR,
      .queueFamilyIndex = capture_set->native_family_index,
      .counterIndexCount = (uint32_t)capture_set->base.info.counter_count,
      .pCounterIndices = capture_set->native_indices,
  };
}

static iree_status_t iree_hal_vulkan_capture_set_check_single_pass(
    const iree_hal_vulkan_capture_set_t* capture_set) {
  const VkQueryPoolPerformanceCreateInfoKHR performance_info =
      iree_hal_vulkan_capture_set_performance_create_info(capture_set);
  uint32_t pass_count = 0;
  iree_vkGetPhysicalDeviceQueueFamilyPerformanceQueryPassesKHR(
      IREE_VULKAN_INSTANCE(capture_set->device.instance_syms),
      capture_set->device.physical_device->handle, &performance_info,
      &pass_count);
  if (pass_count != 1) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "capturing %" PRIhsz
                            " counters takes %u executions of the work",
                            capture_set->base.info.counter_count, pass_count);
  }
  return iree_ok_status();
}

iree_status_t iree_hal_vulkan_capture_set_create(
    const iree_hal_vulkan_capture_device_t* device,
    const iree_hal_queue_family_t* queue_family, uint32_t native_family_index,
    const iree_hal_capture_set_params_t* params,
    iree_allocator_t host_allocator, iree_hal_capture_set_t** out_capture_set) {
  IREE_ASSERT_ARGUMENT(device);
  IREE_ASSERT_ARGUMENT(params);
  IREE_ASSERT_ARGUMENT(out_capture_set);
  *out_capture_set = NULL;
  if (params->kind != IREE_HAL_CAPTURE_KIND_COUNTERS) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "Vulkan has no interface for execution traces");
  }
  if (iree_any_bit_set(params->flags,
                       IREE_HAL_CAPTURE_SET_FLAG_STABLE_CLOCKS)) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "Vulkan has no control over stable clocks");
  }

  iree_host_size_t counters_offset = 0;
  iree_host_size_t native_indices_offset = 0;
  iree_host_size_t storages_offset = 0;
  iree_host_size_t total_size = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      sizeof(iree_hal_vulkan_capture_set_t), &total_size,
      IREE_STRUCT_FIELD(params->counter_count, iree_hal_capture_set_counter_t,
                        &counters_offset),
      IREE_STRUCT_FIELD(params->counter_count, uint32_t,
                        &native_indices_offset),
      IREE_STRUCT_FIELD(params->counter_count, VkPerformanceCounterStorageKHR,
                        &storages_offset)));
  iree_hal_vulkan_capture_set_t* capture_set = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, total_size, (void**)&capture_set));
  capture_set->host_allocator = host_allocator;
  capture_set->device = *device;
  capture_set->native_family_index = native_family_index;
  capture_set->counters =
      (iree_hal_capture_set_counter_t*)((uint8_t*)capture_set +
                                        counters_offset);
  capture_set->native_indices =
      (uint32_t*)((uint8_t*)capture_set + native_indices_offset);
  capture_set->storages =
      (VkPerformanceCounterStorageKHR*)((uint8_t*)capture_set +
                                        storages_offset);
  const uint64_t signature = iree_hal_vulkan_capture_hash(
      IREE_HAL_VULKAN_CAPTURE_HASH_BASIS, params->counter_ids,
      params->counter_count * sizeof(params->counter_ids[0]));
  capture_set->signature = signature ? signature : 1;

  const iree_hal_capture_set_info_t info = {
      .flags = params->flags,
      .counter_count = params->counter_count,
      .counters = capture_set->counters,
      .value_count = params->counter_count,
      .result_length = sizeof(capture_set->signature) +
                       params->counter_count * sizeof(iree_hal_capture_value_t),
      .result_alignment = sizeof(iree_hal_capture_value_t),
  };
  iree_hal_capture_set_initialize(queue_family, &info,
                                  &iree_hal_vulkan_capture_set_vtable,
                                  &capture_set->base);

  iree_status_t status =
      iree_hal_vulkan_capture_set_select_counters(capture_set, params);
  if (iree_status_is_ok(status)) {
    status = iree_hal_vulkan_capture_set_check_single_pass(capture_set);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_vulkan_profiling_lock_acquire(device);
  }
  if (iree_status_is_ok(status)) {
    iree_slim_mutex_initialize(&capture_set->pool_mutex);
    *out_capture_set = &capture_set->base;
  } else {
    iree_allocator_free(host_allocator, capture_set);
  }
  return status;
}

static void iree_hal_vulkan_capture_set_destroy(
    iree_hal_capture_set_t* base_capture_set) {
  iree_hal_vulkan_capture_set_t* capture_set =
      iree_hal_vulkan_capture_set_cast(base_capture_set);
  iree_allocator_t host_allocator = capture_set->host_allocator;
  while (capture_set->idle_pools) {
    iree_hal_vulkan_capture_pool_t* pool = capture_set->idle_pools;
    capture_set->idle_pools = pool->next;
    iree_vkDestroyQueryPool(IREE_VULKAN_DEVICE(capture_set->device.syms),
                            capture_set->device.logical_device, pool->handle,
                            /*pAllocator=*/NULL);
    iree_allocator_free(host_allocator, pool);
  }
  iree_slim_mutex_deinitialize(&capture_set->pool_mutex);
  iree_hal_vulkan_profiling_lock_release(&capture_set->device);
  iree_allocator_free(host_allocator, capture_set);
}

bool iree_hal_vulkan_capture_set_allows_multiple_pools(
    const iree_hal_capture_set_t* capture_set) {
  return iree_hal_vulkan_capture_set_const_cast(capture_set)
      ->device.allows_multiple_pools;
}

static iree_status_t iree_hal_vulkan_capture_set_decode(
    const iree_hal_capture_set_t* base_capture_set,
    iree_const_byte_span_t result, iree_hal_capture_value_t* out_values,
    iree_hal_capture_result_flags_t* out_flags) {
  const iree_hal_vulkan_capture_set_t* capture_set =
      iree_hal_vulkan_capture_set_const_cast(base_capture_set);
  const uint64_t* words = (const uint64_t*)result.data;
  if (words[0] != capture_set->signature) {
    return iree_make_status(IREE_STATUS_DATA_LOSS,
                            "storage does not hold a result of this set");
  }
  memcpy(out_values, &words[1],
         base_capture_set->info.value_count * sizeof(*out_values));
  *out_flags = IREE_HAL_CAPTURE_RESULT_FLAG_NONE;
  return iree_ok_status();
}

static const iree_hal_capture_set_vtable_t iree_hal_vulkan_capture_set_vtable =
    {
        .destroy = iree_hal_vulkan_capture_set_destroy,
        .decode = iree_hal_vulkan_capture_set_decode,
};

static iree_status_t iree_hal_vulkan_capture_pool_create(
    iree_hal_vulkan_capture_set_t* capture_set, uint32_t query_capacity,
    iree_hal_vulkan_capture_pool_t** out_pool) {
  iree_hal_vulkan_capture_pool_t* pool = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(capture_set->host_allocator,
                                             sizeof(*pool), (void**)&pool));
  pool->capture_set = capture_set;
  pool->query_capacity = query_capacity;
  const VkQueryPoolPerformanceCreateInfoKHR performance_info =
      iree_hal_vulkan_capture_set_performance_create_info(capture_set);
  const VkQueryPoolCreateInfo create_info = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .pNext = &performance_info,
      .queryType = VK_QUERY_TYPE_PERFORMANCE_QUERY_KHR,
      .queryCount = query_capacity,
  };
  iree_status_t status =
      iree_vkCreateQueryPool(IREE_VULKAN_DEVICE(capture_set->device.syms),
                             capture_set->device.logical_device, &create_info,
                             /*pAllocator=*/NULL, &pool->handle);
  if (iree_status_is_ok(status)) {
    *out_pool = pool;
  } else {
    iree_allocator_free(capture_set->host_allocator, pool);
  }
  return status;
}

// Leases a pool with at least |query_capacity| reset queries.
static iree_status_t iree_hal_vulkan_capture_set_acquire_pool(
    iree_hal_vulkan_capture_set_t* capture_set, uint32_t query_capacity,
    iree_hal_vulkan_capture_pool_t** out_pool) {
  iree_slim_mutex_lock(&capture_set->pool_mutex);
  iree_hal_vulkan_capture_pool_t** link = &capture_set->idle_pools;
  while (*link && (*link)->query_capacity < query_capacity) {
    link = &(*link)->next;
  }
  iree_hal_vulkan_capture_pool_t* pool = *link;
  if (pool) {
    *link = pool->next;
  }
  iree_slim_mutex_unlock(&capture_set->pool_mutex);
  if (!pool) {
    IREE_RETURN_IF_ERROR(iree_hal_vulkan_capture_pool_create(
        capture_set, query_capacity, &pool));
  }
  // Performance queries cannot be reset by the command buffer that uses them.
  iree_vkResetQueryPool(IREE_VULKAN_DEVICE(capture_set->device.syms),
                        capture_set->device.logical_device, pool->handle,
                        /*firstQuery=*/0, pool->query_capacity);
  pool->next = NULL;
  pool->query_count = 0;
  *out_pool = pool;
  return iree_ok_status();
}

static void iree_hal_vulkan_capture_set_release_pool(
    iree_hal_vulkan_capture_pool_t* pool) {
  iree_hal_vulkan_capture_set_t* capture_set = pool->capture_set;
  iree_slim_mutex_lock(&capture_set->pool_mutex);
  pool->next = capture_set->idle_pools;
  capture_set->idle_pools = pool;
  iree_slim_mutex_unlock(&capture_set->pool_mutex);
}

//===----------------------------------------------------------------------===//
// iree_hal_vulkan_capture_batch_t
//===----------------------------------------------------------------------===//

// One captured interval.
typedef struct iree_hal_vulkan_capture_interval_t {
  // Leased pool of the interval's set.
  iree_hal_vulkan_capture_pool_t* pool;
  // Query in |pool|.
  uint32_t query_index;
  // Resolved result range, borrowed from the submission.
  iree_hal_buffer_ref_t target_ref;
} iree_hal_vulkan_capture_interval_t;

struct iree_hal_vulkan_capture_batch_t {
  // Allocator the batch came from.
  iree_allocator_t host_allocator;
  // Leased pools, one per set.
  iree_hal_vulkan_capture_pool_t* pools;
  // Whether the interval being recorded is captured.
  bool is_capturing;
  // Number of entries available in |intervals|.
  uint32_t interval_capacity;
  // Number of intervals captured so far.
  uint32_t interval_count;
  // Captured intervals in recording order.
  iree_hal_vulkan_capture_interval_t intervals[];
};

iree_status_t iree_hal_vulkan_capture_batch_create(
    uint32_t interval_capacity, iree_allocator_t host_allocator,
    iree_hal_vulkan_capture_batch_t** out_batch) {
  IREE_ASSERT_ARGUMENT(out_batch);
  *out_batch = NULL;
  iree_host_size_t total_size = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      sizeof(iree_hal_vulkan_capture_batch_t), &total_size,
      IREE_STRUCT_FIELD_FAM(interval_capacity,
                            iree_hal_vulkan_capture_interval_t)));
  iree_hal_vulkan_capture_batch_t* batch = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, total_size, (void**)&batch));
  batch->host_allocator = host_allocator;
  batch->interval_capacity = interval_capacity;
  *out_batch = batch;
  return iree_ok_status();
}

void iree_hal_vulkan_capture_batch_destroy(
    iree_hal_vulkan_capture_batch_t* batch) {
  if (!batch) {
    return;
  }
  while (batch->pools) {
    iree_hal_vulkan_capture_pool_t* pool = batch->pools;
    batch->pools = pool->next;
    iree_hal_vulkan_capture_set_release_pool(pool);
  }
  iree_allocator_free(batch->host_allocator, batch);
}

// Makes everything recorded or submitted earlier finish executing before
// anything recorded later starts.
static void iree_hal_vulkan_capture_record_dependency(
    const iree_hal_vulkan_device_syms_t* syms, VkCommandBuffer command_buffer) {
  const VkMemoryBarrier2 barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
  };
  const VkDependencyInfo dependency = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &barrier,
  };
  iree_vkCmdPipelineBarrier2(IREE_VULKAN_DEVICE(syms), command_buffer,
                             &dependency);
}

// Returns the batch's pool of |capture_set|, leasing it on first use.
static iree_status_t iree_hal_vulkan_capture_batch_lookup_pool(
    iree_hal_vulkan_capture_batch_t* batch,
    iree_hal_vulkan_capture_set_t* capture_set,
    iree_hal_vulkan_capture_pool_t** out_pool) {
  for (iree_hal_vulkan_capture_pool_t* pool = batch->pools; pool;
       pool = pool->next) {
    if (pool->capture_set == capture_set) {
      *out_pool = pool;
      return iree_ok_status();
    }
  }
  IREE_RETURN_IF_ERROR(iree_hal_vulkan_capture_set_acquire_pool(
      capture_set, batch->interval_capacity, out_pool));
  (*out_pool)->next = batch->pools;
  batch->pools = *out_pool;
  return iree_ok_status();
}

iree_status_t iree_hal_vulkan_capture_batch_record_begin(
    iree_hal_vulkan_capture_batch_t* batch,
    const iree_hal_vulkan_device_syms_t* syms, VkCommandBuffer command_buffer,
    iree_hal_capture_set_t* capture_set, iree_hal_buffer_ref_t target_ref) {
  batch->is_capturing = target_ref.buffer != NULL;
  if (!batch->is_capturing) {
    iree_hal_vulkan_capture_record_dependency(syms, command_buffer);
    return iree_ok_status();
  }
  IREE_ASSERT(batch->interval_count < batch->interval_capacity);
  iree_hal_vulkan_capture_pool_t* pool = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_vulkan_capture_batch_lookup_pool(
      batch, iree_hal_vulkan_capture_set_cast(capture_set), &pool));
  iree_hal_vulkan_capture_interval_t* interval =
      &batch->intervals[batch->interval_count++];
  *interval = (iree_hal_vulkan_capture_interval_t){
      .pool = pool,
      .query_index = pool->query_count++,
      .target_ref = target_ref,
  };
  iree_hal_vulkan_capture_record_dependency(syms, command_buffer);
  iree_vkCmdBeginQuery(IREE_VULKAN_DEVICE(syms), command_buffer, pool->handle,
                       interval->query_index, /*flags=*/0);
  return iree_ok_status();
}

void iree_hal_vulkan_capture_batch_record_end(
    iree_hal_vulkan_capture_batch_t* batch,
    const iree_hal_vulkan_device_syms_t* syms, VkCommandBuffer command_buffer) {
  iree_hal_vulkan_capture_record_dependency(syms, command_buffer);
  if (batch->is_capturing) {
    const iree_hal_vulkan_capture_interval_t* interval =
        &batch->intervals[batch->interval_count - 1];
    iree_vkCmdEndQuery(IREE_VULKAN_DEVICE(syms), command_buffer,
                       interval->pool->handle, interval->query_index);
    iree_hal_vulkan_capture_record_dependency(syms, command_buffer);
  }
  batch->is_capturing = false;
}

// Reads one interval into |words|, which holds the set's result length, and
// writes it to the target.
static iree_status_t iree_hal_vulkan_capture_interval_deliver(
    const iree_hal_vulkan_capture_interval_t* interval, uint64_t* words) {
  const iree_hal_vulkan_capture_set_t* capture_set =
      interval->pool->capture_set;
  const iree_host_size_t counter_count = capture_set->base.info.counter_count;
  VkPerformanceCounterResultKHR* results =
      (VkPerformanceCounterResultKHR*)&words[1];
  const iree_host_size_t results_length = counter_count * sizeof(*results);
  IREE_RETURN_IF_ERROR(iree_vkGetQueryPoolResults(
      IREE_VULKAN_DEVICE(capture_set->device.syms),
      capture_set->device.logical_device, interval->pool->handle,
      interval->query_index, /*queryCount=*/1, results_length, results,
      /*stride=*/results_length, /*flags=*/0));
  words[0] = capture_set->signature;
  for (iree_host_size_t i = 0; i < counter_count; ++i) {
    const iree_hal_capture_value_t value =
        iree_hal_vulkan_capture_convert_value(capture_set->storages[i],
                                              results[i]);
    memcpy(&words[1 + i], &value, sizeof(value));
  }
  return iree_hal_buffer_map_write(interval->target_ref.buffer,
                                   interval->target_ref.offset, words,
                                   capture_set->base.info.result_length);
}

iree_status_t iree_hal_vulkan_capture_batch_deliver(
    iree_hal_vulkan_capture_batch_t* batch) {
  iree_device_size_t max_result_length = 0;
  for (uint32_t i = 0; i < batch->interval_count; ++i) {
    const iree_hal_vulkan_capture_set_t* capture_set =
        batch->intervals[i].pool->capture_set;
    max_result_length =
        iree_max(max_result_length, capture_set->base.info.result_length);
  }
  if (max_result_length == 0) {
    return iree_ok_status();
  }
  uint64_t* words = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      batch->host_allocator, (iree_host_size_t)max_result_length,
      (void**)&words));
  iree_status_t status = iree_ok_status();
  for (uint32_t i = 0; i < batch->interval_count && iree_status_is_ok(status);
       ++i) {
    status =
        iree_hal_vulkan_capture_interval_deliver(&batch->intervals[i], words);
  }
  iree_allocator_free(batch->host_allocator, words);
  return status;
}
