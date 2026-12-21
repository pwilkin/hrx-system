// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cstdint>
#include <cstring>
#include <vector>

#include "amdf/gpu_profiling.h"
#include "gtest/gtest.h"
#include "libamdf/cts/gpu/gpu_device_fixture.h"
#include "util/provider.h"

namespace {

const amdf_gpu_profiling_api_t* QueryProfilingApi() {
  const amdf_api_t* api = nullptr;
  EXPECT_EQ(amdf_cts_provider_query_api()(AMDF_ABI_VERSION_LATEST,
                                          AMDF_ABI_VERSION_LATEST, &api),
            AMDF_STATUS_OK);
  const void* extension = nullptr;
  EXPECT_EQ(api->query_extension(AMDF_EXTENSION_GPU_PROFILING,
                                 AMDF_GPU_PROFILING_EXTENSION_VERSION_1,
                                 AMDF_GPU_PROFILING_EXTENSION_VERSION_LATEST,
                                 &extension),
            AMDF_STATUS_OK);
  return static_cast<const amdf_gpu_profiling_api_t*>(extension);
}

amdf_gpu_counter_layout_t MakeLayout() {
  amdf_gpu_counter_layout_t layout = {};
  layout.type = AMDF_STRUCTURE_TYPE_GPU_COUNTER_LAYOUT;
  layout.structure_size = sizeof(layout);
  return layout;
}

TEST(GpuProfilingExtensionTest, PublishesACompleteTableWithoutADevice) {
  const amdf_gpu_profiling_api_t* api = QueryProfilingApi();
  ASSERT_NE(api, nullptr);
  EXPECT_EQ(api->structure_size, sizeof(*api));
  EXPECT_EQ(api->extension_version,
            AMDF_GPU_PROFILING_EXTENSION_VERSION_LATEST);
  EXPECT_NE(api->device_enumerate_counters, nullptr);
  EXPECT_NE(api->device_query_counter_layout, nullptr);
  EXPECT_NE(api->counter_layout_encode, nullptr);
  EXPECT_NE(api->counter_layout_query_relocations, nullptr);
  EXPECT_NE(api->counter_layout_decode, nullptr);
  EXPECT_NE(api->clock_lease_create, nullptr);
  EXPECT_NE(api->clock_lease_destroy, nullptr);
}

TEST(GpuProfilingExtensionTest, RejectsAnUnknownVersion) {
  const amdf_api_t* api = nullptr;
  ASSERT_EQ(amdf_cts_provider_query_api()(AMDF_ABI_VERSION_LATEST,
                                          AMDF_ABI_VERSION_LATEST, &api),
            AMDF_STATUS_OK);
  const void* const sentinel = reinterpret_cast<const void*>(uintptr_t{1});
  const void* extension = sentinel;
  EXPECT_EQ(api->query_extension(
                AMDF_EXTENSION_GPU_PROFILING,
                AMDF_GPU_PROFILING_EXTENSION_VERSION_LATEST + 1,
                AMDF_GPU_PROFILING_EXTENSION_VERSION_LATEST + 1, &extension),
            amdf_make_api_status(AMDF_STATUS_CODE_VERSION_MISMATCH));
  EXPECT_EQ(extension, sentinel);
}

TEST_F(GpuDeviceFixture, CounterCatalogDescribesEveryLayout) {
  const amdf_gpu_profiling_api_t* profiling = QueryProfilingApi();
  ASSERT_NE(profiling, nullptr);
  uint32_t count = UINT32_MAX;
  const amdf_status_t status =
      profiling->device_enumerate_counters(device_, 0, nullptr, &count);
  amdf_gpu_counter_layout_t layout = MakeLayout();
  const amdf_gpu_counter_id_t waves = AMDF_GPU_COUNTER_ID_SQG_WAVES;
  if (status == amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED)) {
    EXPECT_EQ(count, UINT32_MAX);
    EXPECT_EQ(
        profiling->device_query_counter_layout(device_, 1, &waves, &layout),
        amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED));
    GTEST_SKIP() << "device has no counter register table";
  }
  ASSERT_EQ(status, AMDF_STATUS_OK);
  ASSERT_GT(count, 0u);
  std::vector<amdf_gpu_counter_info_t> infos(count);
  ASSERT_EQ(profiling->device_enumerate_counters(device_, count, infos.data(),
                                                 &count),
            AMDF_STATUS_OK);
  for (const amdf_gpu_counter_info_t& info : infos) {
    SCOPED_TRACE(info.name);
    EXPECT_GT(info.instance_count, 0u);
    EXPECT_GT(info.simultaneous_count, 0u);
    layout = MakeLayout();
    ASSERT_EQ(
        profiling->device_query_counter_layout(device_, 1, &info.id, &layout),
        AMDF_STATUS_OK);
    EXPECT_EQ(layout.counter_count, 1u);
    EXPECT_EQ(layout.value_count, info.instance_count);
    EXPECT_EQ(layout.counters[0].id, info.id);
    EXPECT_EQ(layout.counters[0].native_event, info.native_event);
  }
}

TEST_F(GpuDeviceFixture, RejectsInvalidCounterSelectionsWithoutOutput) {
  const amdf_gpu_profiling_api_t* profiling = QueryProfilingApi();
  ASSERT_NE(profiling, nullptr);
  uint32_t count = 0;
  if (profiling->device_enumerate_counters(device_, 0, nullptr, &count) ==
      amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED)) {
    GTEST_SKIP() << "device has no counter register table";
  }
  const amdf_gpu_counter_layout_t untouched = MakeLayout();
  amdf_gpu_counter_layout_t layout = untouched;
  const amdf_gpu_counter_id_t repeated[] = {AMDF_GPU_COUNTER_ID_SQG_WAVES,
                                            AMDF_GPU_COUNTER_ID_SQG_WAVES};
  const amdf_gpu_counter_id_t unknown = 0x7fffffffu;
  EXPECT_EQ(
      profiling->device_query_counter_layout(device_, 0, nullptr, &layout),
      amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT));
  EXPECT_EQ(
      profiling->device_query_counter_layout(device_, 2, repeated, &layout),
      amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT));
  EXPECT_EQ(
      profiling->device_query_counter_layout(device_, 1, &unknown, &layout),
      amdf_make_api_status(AMDF_STATUS_CODE_NOT_FOUND));
  EXPECT_EQ(
      profiling->device_query_counter_layout(nullptr, 1, repeated, &layout),
      amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT));
  EXPECT_EQ(std::memcmp(&layout, &untouched, sizeof(layout)), 0);
  EXPECT_EQ(profiling->clock_lease_create(nullptr, nullptr),
            amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT));
  EXPECT_EQ(profiling->clock_lease_destroy(nullptr),
            amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT));
}

}  // namespace
