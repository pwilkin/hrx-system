// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/vulkan/capture.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

#if !IREE_HAL_VULKAN_LIBVULKAN_STATIC
namespace iree::hal::vulkan {
namespace {

constexpr uint32_t kFamilyIndex = 1;

// Replaces the native driver. Every handle points at the instance, so that the
// production component runs unchanged on top of it.
struct FakeDriver {
  // One native query pool.
  struct Pool {
    // Native indices of the captured counters.
    std::vector<uint32_t> counters;
    // Number of queries.
    uint32_t query_count = 0;
    // Number of host resets.
    int reset_count = 0;
  };

  // Commands in recording order: Barrier, begin (Q) and end (E) with a query.
  std::vector<std::pair<char, uint32_t>> commands;
  // Barriers in recording order.
  std::vector<VkMemoryBarrier2> barriers;
  // Live pools.
  std::vector<Pool*> pools;
  // Number of pools ever created.
  int pool_create_count = 0;
  // Executions needed to capture the selected counters.
  uint32_t pass_count = 1;
  // Result of the next lock acquisition.
  VkResult lock_result = VK_SUCCESS;
  // Successful acquisitions minus releases.
  int lock_count = 0;
  // Calls into the native lock.
  int lock_call_count = 0;
  // Result of reading queries.
  VkResult read_result = VK_SUCCESS;

  ~FakeDriver() {
    EXPECT_TRUE(pools.empty());
    EXPECT_EQ(lock_count, 0);
  }

  template <typename Handle>
  static FakeDriver& Get(Handle handle) {
    return *reinterpret_cast<FakeDriver*>(handle);
  }

  static VKAPI_ATTR void VKAPI_CALL
  QueryPasses(VkPhysicalDevice device,
              const VkQueryPoolPerformanceCreateInfoKHR* create_info,
              uint32_t* out_pass_count) {
    EXPECT_EQ(create_info->sType,
              VK_STRUCTURE_TYPE_QUERY_POOL_PERFORMANCE_CREATE_INFO_KHR);
    EXPECT_EQ(create_info->queueFamilyIndex, kFamilyIndex);
    *out_pass_count = Get(device).pass_count;
  }
  static VKAPI_ATTR VkResult VKAPI_CALL
  AcquireLock(VkDevice device, const VkAcquireProfilingLockInfoKHR* info) {
    FakeDriver& driver = Get(device);
    EXPECT_GT(info->timeout, 0u);
    EXPECT_LT(info->timeout, UINT64_MAX);
    ++driver.lock_call_count;
    if (driver.lock_result == VK_SUCCESS) {
      ++driver.lock_count;
    }
    return driver.lock_result;
  }
  static VKAPI_ATTR void VKAPI_CALL ReleaseLock(VkDevice device) {
    --Get(device).lock_count;
  }
  static VKAPI_ATTR VkResult VKAPI_CALL
  CreatePool(VkDevice device, const VkQueryPoolCreateInfo* create_info,
             const VkAllocationCallbacks*, VkQueryPool* out_pool) {
    FakeDriver& driver = Get(device);
    EXPECT_EQ(driver.lock_count, 1);
    EXPECT_EQ(create_info->queryType, VK_QUERY_TYPE_PERFORMANCE_QUERY_KHR);
    const auto* performance_info =
        static_cast<const VkQueryPoolPerformanceCreateInfoKHR*>(
            create_info->pNext);
    EXPECT_EQ(performance_info->queueFamilyIndex, kFamilyIndex);
    auto* pool = new Pool();
    pool->counters.assign(performance_info->pCounterIndices,
                          performance_info->pCounterIndices +
                              performance_info->counterIndexCount);
    pool->query_count = create_info->queryCount;
    driver.pools.push_back(pool);
    ++driver.pool_create_count;
    *out_pool = reinterpret_cast<VkQueryPool>(pool);
    return VK_SUCCESS;
  }
  static VKAPI_ATTR void VKAPI_CALL DestroyPool(VkDevice device,
                                                VkQueryPool handle,
                                                const VkAllocationCallbacks*) {
    FakeDriver& driver = Get(device);
    EXPECT_EQ(driver.lock_count, 1);
    auto* pool = reinterpret_cast<Pool*>(handle);
    driver.pools.erase(
        std::find(driver.pools.begin(), driver.pools.end(), pool));
    delete pool;
  }
  static VKAPI_ATTR void VKAPI_CALL ResetPool(VkDevice, VkQueryPool handle,
                                              uint32_t first, uint32_t count) {
    auto* pool = reinterpret_cast<Pool*>(handle);
    EXPECT_EQ(first, 0u);
    EXPECT_EQ(count, pool->query_count);
    ++pool->reset_count;
  }
  static VKAPI_ATTR VkResult VKAPI_CALL ReadPool(VkDevice device,
                                                 VkQueryPool handle,
                                                 uint32_t first, uint32_t count,
                                                 size_t data_size, void* data,
                                                 VkDeviceSize stride,
                                                 VkQueryResultFlags flags) {
    const auto* pool = reinterpret_cast<const Pool*>(handle);
    EXPECT_LT(first, pool->query_count);
    EXPECT_EQ(count, 1u);
    EXPECT_EQ(data_size,
              pool->counters.size() * sizeof(VkPerformanceCounterResultKHR));
    EXPECT_EQ(stride, data_size);
    EXPECT_EQ(flags, 0u);
    auto* results = static_cast<VkPerformanceCounterResultKHR*>(data);
    for (size_t i = 0; i < pool->counters.size(); ++i) {
      results[i] = Value(pool->counters[i], first);
    }
    return Get(device).read_result;
  }
  static VKAPI_ATTR void VKAPI_CALL BeginQuery(VkCommandBuffer commands,
                                               VkQueryPool, uint32_t query,
                                               VkQueryControlFlags flags) {
    EXPECT_EQ(flags, 0u);
    Get(commands).commands.push_back({'Q', query});
  }
  static VKAPI_ATTR void VKAPI_CALL EndQuery(VkCommandBuffer commands,
                                             VkQueryPool, uint32_t query) {
    Get(commands).commands.push_back({'E', query});
  }
  static VKAPI_ATTR void VKAPI_CALL
  Barrier(VkCommandBuffer commands, const VkDependencyInfo* dependency) {
    FakeDriver& driver = Get(commands);
    driver.commands.push_back({'B', 0});
    ASSERT_EQ(dependency->memoryBarrierCount, 1u);
    driver.barriers.push_back(dependency->pMemoryBarriers[0]);
  }

  // Result of one counter in one query, in the counter's native storage.
  static VkPerformanceCounterResultKHR Value(uint32_t counter, uint32_t query);
};

struct FakeCounter {
  VkPerformanceCounterScopeKHR scope;
  VkPerformanceCounterStorageKHR storage;
  VkPerformanceCounterUnitKHR unit;
  // Last word of the RADV identifier.
  uint32_t radv_id;
  const char* name;
};

const FakeCounter kCounters[] = {
    {VK_PERFORMANCE_COUNTER_SCOPE_COMMAND_KHR,
     VK_PERFORMANCE_COUNTER_STORAGE_FLOAT64_KHR,
     VK_PERFORMANCE_COUNTER_UNIT_CYCLES_KHR, 0, "GPU active cycles"},
    {VK_PERFORMANCE_COUNTER_SCOPE_COMMAND_BUFFER_KHR,
     VK_PERFORMANCE_COUNTER_STORAGE_FLOAT64_KHR,
     VK_PERFORMANCE_COUNTER_UNIT_GENERIC_KHR, 1, "Waves"},
    {VK_PERFORMANCE_COUNTER_SCOPE_COMMAND_KHR,
     VK_PERFORMANCE_COUNTER_STORAGE_FLOAT64_KHR,
     VK_PERFORMANCE_COUNTER_UNIT_GENERIC_KHR, 1, "Waves"},
    {VK_PERFORMANCE_COUNTER_SCOPE_COMMAND_KHR,
     VK_PERFORMANCE_COUNTER_STORAGE_UINT32_KHR,
     VK_PERFORMANCE_COUNTER_UNIT_GENERIC_KHR, 14, "Something else"},
    {VK_PERFORMANCE_COUNTER_SCOPE_COMMAND_KHR,
     VK_PERFORMANCE_COUNTER_STORAGE_UINT64_KHR,
     VK_PERFORMANCE_COUNTER_UNIT_BYTES_KHR, 100, "u64"},
    {VK_PERFORMANCE_COUNTER_SCOPE_COMMAND_KHR,
     VK_PERFORMANCE_COUNTER_STORAGE_INT32_KHR,
     VK_PERFORMANCE_COUNTER_UNIT_KELVIN_KHR, 101, "i32"},
    {VK_PERFORMANCE_COUNTER_SCOPE_COMMAND_KHR,
     VK_PERFORMANCE_COUNTER_STORAGE_INT64_KHR,
     VK_PERFORMANCE_COUNTER_UNIT_NANOSECONDS_KHR, 102, "i64"},
    {VK_PERFORMANCE_COUNTER_SCOPE_COMMAND_KHR,
     VK_PERFORMANCE_COUNTER_STORAGE_FLOAT32_KHR,
     VK_PERFORMANCE_COUNTER_UNIT_BYTES_KHR, 16, "L2 cache hit ratio"},
    {VK_PERFORMANCE_COUNTER_SCOPE_RENDER_PASS_KHR,
     VK_PERFORMANCE_COUNTER_STORAGE_FLOAT32_KHR,
     VK_PERFORMANCE_COUNTER_UNIT_GENERIC_KHR, 103, "render pass"},
};

VkPerformanceCounterResultKHR FakeDriver::Value(uint32_t counter,
                                                uint32_t query) {
  VkPerformanceCounterResultKHR result;
  // Bits the storage type does not cover must not reach the decoded value.
  std::memset(&result, 0xCD, sizeof(result));
  const int64_t value = 100 * static_cast<int64_t>(counter) + query;
  switch (kCounters[counter].storage) {
    case VK_PERFORMANCE_COUNTER_STORAGE_INT32_KHR:
      result.int32 = static_cast<int32_t>(-value);
      break;
    case VK_PERFORMANCE_COUNTER_STORAGE_INT64_KHR:
      result.int64 = -value;
      break;
    case VK_PERFORMANCE_COUNTER_STORAGE_UINT32_KHR:
      result.uint32 = static_cast<uint32_t>(value);
      break;
    case VK_PERFORMANCE_COUNTER_STORAGE_UINT64_KHR:
      result.uint64 = value;
      break;
    case VK_PERFORMANCE_COUNTER_STORAGE_FLOAT32_KHR:
      result.float32 = static_cast<float>(value) + 0.5f;
      break;
    default:
      result.float64 = static_cast<double>(value) + 0.25;
      break;
  }
  return result;
}

class VulkanCaptureTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_hal_vulkan_profiling_lock_initialize(&lock_);
    for (size_t i = 0; i < std::size(kCounters); ++i) {
      VkPerformanceCounterKHR counter = {
          VK_STRUCTURE_TYPE_PERFORMANCE_COUNTER_KHR};
      counter.scope = kCounters[i].scope;
      counter.storage = kCounters[i].storage;
      counter.unit = kCounters[i].unit;
      std::memcpy(counter.uuid, "RADV", 4);
      std::memcpy(&counter.uuid[12], &kCounters[i].radv_id, 4);
      counters_.push_back(counter);
      VkPerformanceCounterDescriptionKHR description = {
          VK_STRUCTURE_TYPE_PERFORMANCE_COUNTER_DESCRIPTION_KHR};
      std::snprintf(description.name, sizeof(description.name), "%s",
                    kCounters[i].name);
      std::snprintf(description.category, sizeof(description.category), "%s",
                    "category");
      std::snprintf(description.description, sizeof(description.description),
                    "%s", "description");
      descriptions_.push_back(description);
    }
    lists_[kFamilyIndex] = {static_cast<uint32_t>(counters_.size()),
                            counters_.data(), descriptions_.data()};
    physical_device_.handle = reinterpret_cast<VkPhysicalDevice>(&driver_);
    physical_device_.driver_properties.driverID = VK_DRIVER_ID_MESA_RADV;
    physical_device_.performance_counters = lists_.data();
    instance_syms_.vkGetPhysicalDeviceQueueFamilyPerformanceQueryPassesKHR =
        FakeDriver::QueryPasses;
    syms_.vkAcquireProfilingLockKHR = FakeDriver::AcquireLock;
    syms_.vkReleaseProfilingLockKHR = FakeDriver::ReleaseLock;
    syms_.vkCreateQueryPool = FakeDriver::CreatePool;
    syms_.vkDestroyQueryPool = FakeDriver::DestroyPool;
    syms_.vkResetQueryPool = FakeDriver::ResetPool;
    syms_.vkGetQueryPoolResults = FakeDriver::ReadPool;
    syms_.vkCmdBeginQuery = FakeDriver::BeginQuery;
    syms_.vkCmdEndQuery = FakeDriver::EndQuery;
    syms_.vkCmdPipelineBarrier2 = FakeDriver::Barrier;
  }

  void TearDown() override {
    iree_hal_vulkan_profiling_lock_deinitialize(&lock_);
  }

  std::vector<iree_hal_capture_counter_info_t> QueryCounters() {
    iree_host_size_t count = 0;
    iree_status_t status = iree_hal_vulkan_capture_query_counters(
        &physical_device_, kFamilyIndex, 0, nullptr, &count);
    EXPECT_EQ(iree_status_code(status), IREE_STATUS_OUT_OF_RANGE);
    iree_status_free(status);
    std::vector<iree_hal_capture_counter_info_t> infos(count);
    IREE_EXPECT_OK(iree_hal_vulkan_capture_query_counters(
        &physical_device_, kFamilyIndex, infos.size(), infos.data(), &count));
    EXPECT_EQ(count, infos.size());
    return infos;
  }

  iree_status_t CreateSet(
      std::vector<iree_hal_capture_counter_id_t> ids,
      iree_hal_capture_set_t** out_set,
      iree_hal_capture_set_flags_t flags = IREE_HAL_CAPTURE_SET_FLAG_NONE) {
    return CreateSetFrom(
        {
            .flags = flags,
            .counter_count = ids.size(),
            .counter_ids = ids.data(),
        },
        out_set);
  }

  iree_status_t CreateSetFrom(const iree_hal_capture_set_params_t& params,
                              iree_hal_capture_set_t** out_set) {
    const iree_hal_vulkan_capture_device_t device = {
        &instance_syms_,
        &syms_,
        &physical_device_,
        reinterpret_cast<VkDevice>(&driver_),
        &lock_,
        /*allows_multiple_pools=*/true,
    };
    return iree_hal_vulkan_capture_set_create(&device, &queue_family_,
                                              kFamilyIndex, &params,
                                              iree_allocator_system(), out_set);
  }

  // Creates a set of the command-scope counters named |names|.
  iree_hal_capture_set_t* CreateSetByName(std::vector<std::string> names) {
    std::vector<iree_hal_capture_counter_id_t> ids;
    for (const std::string& name : names) {
      for (const auto& info : QueryCounters()) {
        if (name == std::string(info.name.data, info.name.size)) {
          ids.push_back(info.id);
        }
      }
    }
    EXPECT_EQ(ids.size(), names.size());
    iree_hal_capture_set_t* capture_set = nullptr;
    IREE_EXPECT_OK(CreateSet(ids, &capture_set));
    return capture_set;
  }

  // Wraps |storage| in a buffer the host can write.
  iree_hal_buffer_t* WrapResults(std::vector<uint64_t>& storage) {
    iree_hal_buffer_t* buffer = nullptr;
    const iree_device_size_t length = storage.size() * sizeof(storage[0]);
    IREE_EXPECT_OK(iree_hal_heap_buffer_wrap(
        iree_hal_buffer_placement_undefined(),
        IREE_HAL_MEMORY_TYPE_HOST_LOCAL | IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE,
        IREE_HAL_MEMORY_ACCESS_ALL,
        IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_MAPPING, length,
        iree_make_byte_span(storage.data(), length),
        iree_hal_buffer_release_callback_null(), iree_allocator_system(),
        &buffer));
    return buffer;
  }

  void RecordInterval(iree_hal_vulkan_capture_batch_t* batch,
                      iree_hal_capture_set_t* capture_set,
                      iree_hal_buffer_t* buffer, iree_device_size_t offset) {
    const auto commands = reinterpret_cast<VkCommandBuffer>(&driver_);
    IREE_ASSERT_OK(iree_hal_vulkan_capture_batch_record_begin(
        batch, &syms_, commands, capture_set,
        iree_hal_make_buffer_ref(
            buffer, offset,
            iree_hal_capture_set_info(capture_set)->result_length)));
    iree_hal_vulkan_capture_batch_record_end(batch, &syms_, commands);
  }

  // Decodes the result at |words|.
  static std::vector<iree_hal_capture_value_t> Decode(
      const iree_hal_capture_set_t* capture_set, const uint64_t* words) {
    const iree_hal_capture_set_info_t* info =
        iree_hal_capture_set_info(capture_set);
    std::vector<iree_hal_capture_value_t> values(info->value_count);
    iree_hal_capture_result_flags_t flags = UINT32_MAX;
    IREE_EXPECT_OK(iree_hal_capture_set_decode(
        capture_set, iree_make_const_byte_span(words, info->result_length),
        values.size(), values.data(), &flags));
    EXPECT_EQ(flags, IREE_HAL_CAPTURE_RESULT_FLAG_NONE);
    return values;
  }

  FakeDriver driver_;
  iree_hal_queue_family_t queue_family_ = {};
  iree_hal_vulkan_instance_syms_t instance_syms_ = {};
  iree_hal_vulkan_device_syms_t syms_ = {};
  iree_hal_vulkan_physical_device_snapshot_t physical_device_ = {};
  std::vector<VkPerformanceCounterKHR> counters_;
  std::vector<VkPerformanceCounterDescriptionKHR> descriptions_;
  std::array<iree_hal_vulkan_performance_counter_list_t, 2> lists_ = {};
  iree_hal_vulkan_profiling_lock_t lock_;
};

TEST_F(VulkanCaptureTest, ListsOnlyCountersThatCommandsCanCapture) {
  const auto infos = QueryCounters();
  ASSERT_EQ(infos.size(), 7u);
  std::set<iree_hal_capture_counter_id_t> ids;
  for (const auto& info : infos) {
    ids.insert(info.id);
    EXPECT_EQ(info.instance, IREE_HAL_CAPTURE_INSTANCE_DEVICE);
    EXPECT_EQ(info.attribution, IREE_HAL_CAPTURE_ATTRIBUTION_DEVICE);
    EXPECT_EQ(info.value_count, 1u);
    EXPECT_TRUE(iree_string_view_equal(info.group, IREE_SV("category")));
    EXPECT_TRUE(
        iree_string_view_equal(info.description, IREE_SV("description")));
  }
  EXPECT_EQ(ids.size(), infos.size());

  const struct {
    const char* name;
    iree_hal_capture_metric_t metric;
    iree_hal_capture_unit_t unit;
    iree_hal_capture_value_type_t value_type;
  } expected[] = {
      {"GPU active cycles", IREE_HAL_CAPTURE_METRIC_NATIVE,
       IREE_HAL_CAPTURE_UNIT_CYCLES, IREE_HAL_CAPTURE_VALUE_TYPE_FLOAT64},
      {"Waves", IREE_HAL_CAPTURE_METRIC_SUBGROUPS, IREE_HAL_CAPTURE_UNIT_COUNT,
       IREE_HAL_CAPTURE_VALUE_TYPE_FLOAT64},
      // The identifier of a cache hit ratio with another name.
      {"Something else", IREE_HAL_CAPTURE_METRIC_NATIVE,
       IREE_HAL_CAPTURE_UNIT_NATIVE, IREE_HAL_CAPTURE_VALUE_TYPE_UINT64},
      {"u64", IREE_HAL_CAPTURE_METRIC_NATIVE, IREE_HAL_CAPTURE_UNIT_BYTES,
       IREE_HAL_CAPTURE_VALUE_TYPE_UINT64},
      {"i32", IREE_HAL_CAPTURE_METRIC_NATIVE, IREE_HAL_CAPTURE_UNIT_NATIVE,
       IREE_HAL_CAPTURE_VALUE_TYPE_FLOAT64},
      {"i64", IREE_HAL_CAPTURE_METRIC_NATIVE, IREE_HAL_CAPTURE_UNIT_NANOSECONDS,
       IREE_HAL_CAPTURE_VALUE_TYPE_FLOAT64},
      {"L2 cache hit ratio", IREE_HAL_CAPTURE_METRIC_NATIVE,
       IREE_HAL_CAPTURE_UNIT_PERCENTAGE, IREE_HAL_CAPTURE_VALUE_TYPE_FLOAT64},
  };
  for (size_t i = 0; i < infos.size(); ++i) {
    SCOPED_TRACE(expected[i].name);
    EXPECT_EQ(std::string(infos[i].name.data, infos[i].name.size),
              expected[i].name);
    EXPECT_EQ(infos[i].metric, expected[i].metric);
    EXPECT_EQ(infos[i].unit, expected[i].unit);
    EXPECT_EQ(infos[i].value_type, expected[i].value_type);
  }

  iree_host_size_t count = 0;
  IREE_EXPECT_OK(iree_hal_vulkan_capture_query_counters(
      &physical_device_, /*native_family_index=*/0, 0, nullptr, &count));
  EXPECT_EQ(count, 0u);
}

TEST_F(VulkanCaptureTest, TrustsKnownNamesOnlyFromTheirDriver) {
  physical_device_.driver_properties.driverID = VK_DRIVER_ID_MESA_TURNIP;
  for (const auto& info : QueryCounters()) {
    EXPECT_EQ(info.metric, IREE_HAL_CAPTURE_METRIC_NATIVE);
  }
}

TEST_F(VulkanCaptureTest, IdentifiersDoNotDependOnEnumerationOrder) {
  const auto before = QueryCounters();
  std::reverse(counters_.begin(), counters_.end());
  std::reverse(descriptions_.begin(), descriptions_.end());
  auto after = QueryCounters();
  std::reverse(after.begin(), after.end());
  ASSERT_EQ(before.size(), after.size());
  for (size_t i = 0; i < before.size(); ++i) {
    EXPECT_EQ(before[i].id, after[i].id);
  }
}

TEST_F(VulkanCaptureTest, RejectsSelectionsItCannotCapture) {
  const auto infos = QueryCounters();
  iree_hal_capture_set_t* capture_set = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND,
                        CreateSet({infos[0].id, 1}, &capture_set));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED,
                        CreateSet({infos[0].id}, &capture_set,
                                  IREE_HAL_CAPTURE_SET_FLAG_STABLE_CLOCKS));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_UNIMPLEMENTED,
      CreateSetFrom({.kind = IREE_HAL_CAPTURE_KIND_EXECUTION_TRACE},
                    &capture_set));
  driver_.pass_count = 2;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        CreateSet({infos[0].id}, &capture_set));
  EXPECT_EQ(capture_set, nullptr);
  EXPECT_EQ(driver_.lock_call_count, 0);
}

TEST_F(VulkanCaptureTest, SetsShareOneProfilingLock) {
  iree_hal_capture_set_t* first = CreateSetByName({"Waves"});
  iree_hal_capture_set_t* second = CreateSetByName({"u64"});
  EXPECT_EQ(driver_.lock_call_count, 1);
  iree_hal_capture_set_release(first);
  EXPECT_EQ(driver_.lock_count, 1);
  iree_hal_capture_set_release(second);
  EXPECT_EQ(driver_.lock_count, 0);

  const iree_hal_capture_counter_id_t id = QueryCounters()[0].id;
  iree_hal_capture_set_t* capture_set = nullptr;
  for (VkResult result : {VK_TIMEOUT, VK_ERROR_UNKNOWN}) {
    driver_.lock_result = result;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_UNAVAILABLE,
                          CreateSet({id}, &capture_set));
  }
  driver_.lock_result = VK_ERROR_OUT_OF_HOST_MEMORY;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        CreateSet({id}, &capture_set));
  EXPECT_EQ(capture_set, nullptr);

  // A failed acquisition leaves nothing behind.
  driver_.lock_result = VK_SUCCESS;
  IREE_ASSERT_OK(CreateSet({id}, &capture_set));
  EXPECT_EQ(driver_.lock_count, 1);
  iree_hal_capture_set_release(capture_set);
}

TEST_F(VulkanCaptureTest, OrdersEverythingAroundTheQuery) {
  iree_hal_capture_set_t* capture_set = CreateSetByName({"Waves"});
  std::vector<uint64_t> storage(4);
  iree_hal_buffer_t* buffer = WrapResults(storage);
  iree_hal_vulkan_capture_batch_t* batch = nullptr;
  IREE_ASSERT_OK(
      iree_hal_vulkan_capture_batch_create(3, iree_allocator_system(), &batch));
  RecordInterval(batch, capture_set, buffer, 0);
  RecordInterval(batch, capture_set, /*buffer=*/nullptr, 0);
  RecordInterval(batch, capture_set, buffer, 16);
  EXPECT_EQ(driver_.commands,
            (std::vector<std::pair<char, uint32_t>>{{'B', 0},
                                                    {'Q', 0},
                                                    {'B', 0},
                                                    {'E', 0},
                                                    {'B', 0},
                                                    {'B', 0},
                                                    {'B', 0},
                                                    {'B', 0},
                                                    {'Q', 1},
                                                    {'B', 0},
                                                    {'E', 1},
                                                    {'B', 0}}));
  for (const VkMemoryBarrier2& barrier : driver_.barriers) {
    EXPECT_EQ(barrier.srcStageMask, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
    EXPECT_EQ(barrier.dstStageMask, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
  }
  // The host resets queries, because the recorded commands may not.
  ASSERT_EQ(driver_.pools.size(), 1u);
  EXPECT_EQ(driver_.pools[0]->reset_count, 1);

  IREE_ASSERT_OK(iree_hal_vulkan_capture_batch_deliver(batch));
  EXPECT_EQ(Decode(capture_set, &storage[0])[0].f64, 200.25);
  EXPECT_EQ(Decode(capture_set, &storage[2])[0].f64, 201.25);
  iree_hal_vulkan_capture_batch_destroy(batch);
  iree_hal_buffer_release(buffer);
  iree_hal_capture_set_release(capture_set);
}

TEST_F(VulkanCaptureTest, WidensEveryStorageTypeInRequestedOrder) {
  iree_hal_capture_set_t* capture_set =
      CreateSetByName({"i64", "Something else", "L2 cache hit ratio", "u64",
                       "i32", "GPU active cycles"});
  const iree_hal_capture_set_info_t* info =
      iree_hal_capture_set_info(capture_set);
  ASSERT_EQ(info->value_count, 6u);
  EXPECT_EQ(info->result_length, 7 * sizeof(uint64_t));
  EXPECT_EQ(info->result_alignment, 8u);
  std::vector<uint64_t> storage(7);
  iree_hal_buffer_t* buffer = WrapResults(storage);
  iree_hal_vulkan_capture_batch_t* batch = nullptr;
  IREE_ASSERT_OK(
      iree_hal_vulkan_capture_batch_create(1, iree_allocator_system(), &batch));
  RecordInterval(batch, capture_set, buffer, 0);
  IREE_ASSERT_OK(iree_hal_vulkan_capture_batch_deliver(batch));
  const auto values = Decode(capture_set, storage.data());
  EXPECT_EQ(values[0].f64, -600.0);
  EXPECT_EQ(values[1].u64, 300u);
  EXPECT_EQ(values[2].f64, 700.5);
  EXPECT_EQ(values[3].u64, 400u);
  EXPECT_EQ(values[4].f64, -500.0);
  EXPECT_EQ(values[5].f64, 0.25);
  iree_hal_vulkan_capture_batch_destroy(batch);
  iree_hal_buffer_release(buffer);
  iree_hal_capture_set_release(capture_set);
}

TEST_F(VulkanCaptureTest, RejectsBytesItDidNotWrite) {
  iree_hal_capture_set_t* waves = CreateSetByName({"Waves"});
  iree_hal_capture_set_t* cycles = CreateSetByName({"GPU active cycles"});
  std::vector<uint64_t> storage(2);
  iree_hal_capture_value_t value = {};
  iree_hal_capture_result_flags_t flags = 0;
  const auto bytes = iree_make_const_byte_span(storage.data(), 16);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_DATA_LOSS,
      iree_hal_capture_set_decode(waves, bytes, 1, &value, &flags));

  iree_hal_buffer_t* buffer = WrapResults(storage);
  iree_hal_vulkan_capture_batch_t* batch = nullptr;
  IREE_ASSERT_OK(
      iree_hal_vulkan_capture_batch_create(1, iree_allocator_system(), &batch));
  RecordInterval(batch, cycles, buffer, 0);
  IREE_ASSERT_OK(iree_hal_vulkan_capture_batch_deliver(batch));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_DATA_LOSS,
      iree_hal_capture_set_decode(waves, bytes, 1, &value, &flags));
  IREE_EXPECT_OK(iree_hal_capture_set_decode(cycles, bytes, 1, &value, &flags));
  iree_hal_vulkan_capture_batch_destroy(batch);
  iree_hal_buffer_release(buffer);
  iree_hal_capture_set_release(cycles);
  iree_hal_capture_set_release(waves);
}

TEST_F(VulkanCaptureTest, OverlappingBatchesUseDistinctPools) {
  iree_hal_capture_set_t* capture_set = CreateSetByName({"Waves"});
  iree_hal_capture_set_t* other_set = CreateSetByName({"u64"});
  std::vector<uint64_t> storage(2);
  iree_hal_buffer_t* buffer = WrapResults(storage);
  iree_hal_vulkan_capture_batch_t* batches[2] = {};
  for (auto& batch : batches) {
    IREE_ASSERT_OK(iree_hal_vulkan_capture_batch_create(
        2, iree_allocator_system(), &batch));
    RecordInterval(batch, capture_set, buffer, 0);
    RecordInterval(batch, other_set, buffer, 0);
  }
  EXPECT_EQ(driver_.pool_create_count, 4);
  for (auto& batch : batches) {
    iree_hal_vulkan_capture_batch_destroy(batch);
  }

  // Returned pools serve later batches after another reset.
  IREE_ASSERT_OK(iree_hal_vulkan_capture_batch_create(
      1, iree_allocator_system(), &batches[0]));
  RecordInterval(batches[0], capture_set, buffer, 0);
  EXPECT_EQ(driver_.pool_create_count, 4);
  EXPECT_EQ(driver_.commands[driver_.commands.size() - 4],
            (std::pair<char, uint32_t>{'Q', 0}));
  iree_hal_vulkan_capture_batch_destroy(batches[0]);

  // A larger batch does not fit.
  IREE_ASSERT_OK(iree_hal_vulkan_capture_batch_create(
      3, iree_allocator_system(), &batches[0]));
  RecordInterval(batches[0], capture_set, buffer, 0);
  EXPECT_EQ(driver_.pool_create_count, 5);
  iree_hal_vulkan_capture_batch_destroy(batches[0]);
  iree_hal_vulkan_capture_batch_destroy(nullptr);
  iree_hal_buffer_release(buffer);
  iree_hal_capture_set_release(other_set);
  iree_hal_capture_set_release(capture_set);
}

TEST_F(VulkanCaptureTest, FailedReadLeavesTheTargetUntouched) {
  iree_hal_capture_set_t* capture_set = CreateSetByName({"Waves"});
  std::vector<uint64_t> storage(2);
  iree_hal_buffer_t* buffer = WrapResults(storage);
  iree_hal_vulkan_capture_batch_t* batch = nullptr;
  IREE_ASSERT_OK(
      iree_hal_vulkan_capture_batch_create(1, iree_allocator_system(), &batch));
  RecordInterval(batch, capture_set, buffer, 0);
  // Every query completed before delivery, so an unavailable one is an error.
  for (VkResult result : {VK_NOT_READY, VK_ERROR_DEVICE_LOST}) {
    driver_.read_result = result;
    iree_status_t status = iree_hal_vulkan_capture_batch_deliver(batch);
    EXPECT_FALSE(iree_status_is_ok(status));
    iree_status_free(status);
    EXPECT_EQ(storage, (std::vector<uint64_t>{0, 0}));
  }
  iree_hal_vulkan_capture_batch_destroy(batch);
  iree_hal_buffer_release(buffer);
  iree_hal_capture_set_release(capture_set);
}

}  // namespace
}  // namespace iree::hal::vulkan
#endif  // !IREE_HAL_VULKAN_LIBVULKAN_STATIC
