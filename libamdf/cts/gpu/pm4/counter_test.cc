// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "amdf/gpu_profiling.h"
#include "libamdf/cts/gpu/kernels/transform.h"
#include "libamdf/cts/gpu/kernels/transform_kernels.h"
#include "libamdf/cts/gpu/pm4/dispatch_fixture.h"
#include "libamdf/cts/gpu/pm4/encoding/commands.h"

namespace {

class Pm4CounterTest : public Pm4DispatchTest {
 protected:
  void SetUp() override {
    Pm4DispatchTest::SetUp();
    if (IsSkipped() || HasFatalFailure()) {
      return;
    }
    const void* extension = nullptr;
    ASSERT_EQ(api_->query_extension(AMDF_EXTENSION_GPU_PROFILING,
                                    AMDF_GPU_PROFILING_EXTENSION_VERSION_1,
                                    AMDF_GPU_PROFILING_EXTENSION_VERSION_LATEST,
                                    &extension),
              AMDF_STATUS_OK);
    profiling_ = static_cast<const amdf_gpu_profiling_api_t*>(extension);
    uint32_t count = 0;
    const amdf_status_t status =
        profiling_->device_enumerate_counters(device_, 0, nullptr, &count);
    if (status == amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED)) {
      GTEST_SKIP() << "device has no counter register table";
    }
    ASSERT_EQ(status, AMDF_STATUS_OK);
    counters_.resize(count);
    ASSERT_EQ(profiling_->device_enumerate_counters(device_, count,
                                                    counters_.data(), &count),
              AMDF_STATUS_OK);
  }

  // Sums one counter's values over its hardware instances.
  static uint64_t Total(const amdf_gpu_counter_layout_t& layout,
                        uint32_t counter, const std::vector<uint64_t>& values) {
    uint64_t total = 0;
    for (uint32_t i = 0; i < layout.counters[counter].value_count; ++i) {
      total += values[layout.counters[counter].value_offset + i];
    }
    return total;
  }

  // Negotiated table, valid while the provider is loaded.
  const amdf_gpu_profiling_api_t* profiling_ = nullptr;
  // Complete catalog of the device under test.
  std::vector<amdf_gpu_counter_info_t> counters_;
};

// Two disjoint intervals between one OPEN and one CLOSE measure two dispatches
// of different size. A third dispatch between the intervals belongs to neither.
TEST_F(Pm4CounterTest, IntervalsCountOnlyTheWorkBetweenStartAndSample) {
  const auto* kernel_product =
      kernels::transform::kKernels.Find(gpu_endpoint_info_);
  ASSERT_NE(kernel_product, nullptr)
      << "missing compiled transform kernel for endpoint";
  const auto& kernel = *kernel_product;

  const amdf_gpu_counter_id_t ids[] = {
      AMDF_GPU_COUNTER_ID_SQG_WAVES,
      AMDF_GPU_COUNTER_ID_SQ_WAVES,
      AMDF_GPU_COUNTER_ID_SQG_ITEMS,
      AMDF_GPU_COUNTER_ID_SQ_INSTS_ALL,
  };
  amdf_gpu_counter_layout_t layout = {};
  layout.type = AMDF_STRUCTURE_TYPE_GPU_COUNTER_LAYOUT;
  layout.structure_size = sizeof(layout);
  ASSERT_EQ(profiling_->device_query_counter_layout(device_, 4, ids, &layout),
            AMDF_STATUS_OK);

  // The clock request is device-wide and has one holder. Counting is still
  // meaningful when another process already holds a stable state.
  amdf_gpu_clock_lease_t* lease = nullptr;
  const amdf_status_t lease_status =
      profiling_->clock_lease_create(device_, &lease);
  if (!amdf_status_is_ok(lease_status)) {
    ASSERT_EQ(lease_status, amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EBUSY));
  }
  RecordProperty("stable_clocks", lease != nullptr);

  constexpr uint32_t kGridSizes[3] = {1024, 2048, 512};
  constexpr uint32_t kWordCount = 4096;
  constexpr uint32_t kArgumentStride = 256;
  constexpr uint64_t kStateOffset = 64;
  constexpr uint64_t kSampleOffset = 4096;
  const uint64_t sample_stride = (layout.sample_byte_length + 255ull) & ~255ull;
  const uint64_t observation_length =
      (kSampleOffset + 2 * sample_stride + 4095) & ~4095ull;
  GpuMemory* input = nullptr;
  GpuMemory* output = nullptr;
  GpuMemory* arguments = nullptr;
  GpuMemory* observations = nullptr;
  GpuMemory* sequences = nullptr;
  ASSERT_NO_FATAL_FAILURE(CreateMemory(AMDF_MEMORY_ACCESS_READ,
                                       kWordCount * sizeof(uint32_t), &input));
  ASSERT_NO_FATAL_FAILURE(
      CreateMemory(AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE,
                   kWordCount * sizeof(uint32_t), &output));
  ASSERT_NO_FATAL_FAILURE(
      CreateMemory(AMDF_MEMORY_ACCESS_READ, 4096, &arguments));
  ASSERT_NO_FATAL_FAILURE(
      CreateMemory(AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE,
                   observation_length, &observations));
  std::memset(input->host.pointer, 0, input->info.byte_length);
  std::memset(output->host.pointer, 0, output->info.byte_length);
  std::memset(arguments->host.pointer, 0, arguments->info.byte_length);
  std::memset(observations->host.pointer, 0xa5, observations->info.byte_length);
  std::memset(observations->host.pointer, 0, sizeof(uint32_t));
  for (uint32_t i = 0; i < 3; ++i) {
    const kernels::transform::Arguments payload = {
        input->device_address, output->device_address, kGridSizes[i], i};
    std::memcpy(
        static_cast<uint8_t*>(arguments->host.pointer) + i * kArgumentStride,
        &payload, kernel.arguments.byte_length);
  }
  Pm4ComputeProgram program = {
      0,
      kernel.program.resource1,
      kernel.program.resource2,
      kernel.program.resource3,
      kernel.group_segment_byte_length,
      kernel.wavefront_size,
      {kernel.workgroup_size(), 1, 1},
  };
  ASSERT_NO_FATAL_FAILURE(PrepareProgram(
      kernel.executable, kernel.entry_byte_offset, &program, "pm4"));

  // Five indirect buffers: OPEN, START, both samples, CLOSE.
  struct Step {
    // Encoded sequence.
    amdf_gpu_counter_sequence_t sequence;
    // Destination within the observation storage.
    uint64_t byte_offset;
    // First DWORD and complete DWORD count of the padded indirect buffer.
    uint32_t word_offset;
    uint32_t word_count;
  };
  std::vector<Step> steps = {
      {AMDF_GPU_COUNTER_SEQUENCE_OPEN, kStateOffset},
      {AMDF_GPU_COUNTER_SEQUENCE_START, 0},
      {AMDF_GPU_COUNTER_SEQUENCE_SAMPLE, kSampleOffset},
      {AMDF_GPU_COUNTER_SEQUENCE_SAMPLE, kSampleOffset + sample_stride},
      {AMDF_GPU_COUNTER_SEQUENCE_CLOSE, 0},
  };
  uint32_t word_count = 0;
  for (Step& step : steps) {
    step.word_offset = word_count;
    // Room for the padding NOP, then the next 256-byte boundary.
    step.word_count = (layout.sequences[step.sequence].word_count + 9u) & ~7u;
    word_count += (step.word_count + 63u) & ~63u;
  }
  ASSERT_NO_FATAL_FAILURE(
      CreateMemory(AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_EXECUTE,
                   (word_count * sizeof(uint32_t) + 4095ull) & ~4095ull,
                   AMDF_MEMORY_FLAG_HOST_COHERENT, &sequences));
  for (const Step& step : steps) {
    std::vector<uint32_t> words(step.word_count);
    const uint32_t encoded = layout.sequences[step.sequence].word_count;
    ASSERT_EQ(profiling_->counter_layout_encode(
                  &layout, step.sequence,
                  observations->device_address + step.byte_offset, encoded,
                  words.data()),
              AMDF_STATUS_OK);
    Pm4CommandWriter padding(words.data() + encoded, *pm4_profile_);
    padding.Noop(step.word_count - encoded);
    std::memcpy(
        static_cast<uint32_t*>(sequences->host.pointer) + step.word_offset,
        words.data(), words.size() * sizeof(uint32_t));
  }

  GpuCommandQueue* queue = nullptr;
  ASSERT_NO_FATAL_FAILURE(CreateQueue(&queue));
  Pm4CommandWriter commands(queue->words().data(), *pm4_profile_);
  const auto call = [&](uint32_t step) {
    commands.CallIndirectBuffer(
        sequences->device_address + steps[step].word_offset * sizeof(uint32_t),
        steps[step].word_count);
  };
  const auto dispatch = [&](uint32_t i) {
    commands.BindCompute(program,
                         arguments->device_address + i * kArgumentStride,
                         family_.format_features);
    commands.Dispatch(program, kGridSizes[i], 1, 1);
  };
  // Barriers wait for the earlier dispatches.
  commands.SystemBarrier();
  call(0);
  call(1);
  dispatch(0);
  commands.SystemBarrier();
  call(2);
  dispatch(1);
  commands.SystemBarrier();
  call(1);
  dispatch(2);
  commands.SystemBarrier();
  call(3);
  call(4);
  // Confirms the posted samples before the barrier writes them back.
  commands.WriteData32(observations->device_address + sizeof(uint32_t), 0);
  commands.SystemBarrier();
  commands.WriteData32(observations->device_address, 1);
  commands.PadToEightWords();
  ASSERT_LE(commands.word_count(), queue->words().size());
  ASSERT_NO_FATAL_FAILURE(
      queue->Publish(api_, gpu_api_, commands.word_count()));
  ASSERT_TRUE(GpuWaitEqual<uint32_t>(
      reinterpret_cast<uintptr_t>(observations->host.pointer), 1));
  ASSERT_NO_FATAL_FAILURE(queue->WaitRetired(api_));
  if (lease != nullptr) {
    EXPECT_EQ(profiling_->clock_lease_destroy(lease), AMDF_STATUS_OK);
  }

  const auto* host = static_cast<const uint8_t*>(observations->host.pointer);
  const uint32_t measured[2] = {kGridSizes[0], kGridSizes[2]};
  for (uint32_t i = 0; i < 2; ++i) {
    SCOPED_TRACE(i);
    std::vector<uint64_t> values(layout.value_count);
    amdf_gpu_counter_decode_flags_t flags = 0;
    ASSERT_EQ(profiling_->counter_layout_decode(
                  &layout, host + kStateOffset,
                  host + kSampleOffset + i * sample_stride, layout.value_count,
                  values.data(), &flags),
              AMDF_STATUS_OK);
    EXPECT_EQ(flags, 0u) << "another collector used the counters";
    const uint64_t waves = measured[i] / kernel.wavefront_size;
    const std::string prefix = "interval" + std::to_string(i);
    RecordProperty(prefix + "_waves", std::to_string(Total(layout, 0, values)));
    RecordProperty(prefix + "_instructions",
                   std::to_string(Total(layout, 3, values)));
    // Only verified events promise the predicted count.
    if ((counters_[0].flags & AMDF_GPU_COUNTER_FLAG_VERIFIED) != 0) {
      EXPECT_EQ(Total(layout, 0, values), waves);
      EXPECT_EQ(Total(layout, 1, values), waves);
      EXPECT_EQ(Total(layout, 2, values), measured[i]);
      EXPECT_GE(Total(layout, 3, values), waves);
    }
  }
}

}  // namespace
