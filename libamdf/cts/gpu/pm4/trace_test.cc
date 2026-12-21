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

class Pm4TraceTest : public Pm4DispatchTest {
 protected:
  void SetUp() override {
    Pm4DispatchTest::SetUp();
    if (IsSkipped() || HasFatalFailure()) {
      return;
    }
    const void* extension = nullptr;
    ASSERT_EQ(api_->query_extension(AMDF_EXTENSION_GPU_PROFILING,
                                    AMDF_GPU_PROFILING_EXTENSION_VERSION_2,
                                    AMDF_GPU_PROFILING_EXTENSION_VERSION_LATEST,
                                    &extension),
              AMDF_STATUS_OK);
    profiling_ = static_cast<const amdf_gpu_profiling_api_t*>(extension);
  }

  // Negotiated table, valid while the provider is loaded.
  const amdf_gpu_profiling_api_t* profiling_ = nullptr;
};

// START and STOP are encoded once with address zero and patched, so the run
// covers the relocations together with the registers they feed.
TEST_F(Pm4TraceTest, TracesTheWorkBetweenStartAndStop) {
  const auto* kernel_product =
      kernels::transform::kKernels.Find(gpu_endpoint_info_);
  ASSERT_NE(kernel_product, nullptr)
      << "missing compiled transform kernel for endpoint";
  const auto& kernel = *kernel_product;

  amdf_gpu_trace_selection_t selection = {};
  selection.type = AMDF_STRUCTURE_TYPE_GPU_TRACE_SELECTION;
  selection.structure_size = sizeof(selection);
  selection.workgroup_processor = AMDF_GPU_TRACE_PROCESSOR_FIRST_ACTIVE;
  selection.engine_byte_length = 1024 * 1024;
  amdf_gpu_trace_layout_t layout = {};
  layout.type = AMDF_STRUCTURE_TYPE_GPU_TRACE_LAYOUT;
  layout.structure_size = sizeof(layout);
  const amdf_status_t status =
      profiling_->device_query_trace_layout(device_, &selection, &layout);
  if (status == amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED)) {
    GTEST_SKIP() << "device has no trace register table";
  }
  ASSERT_EQ(status, AMDF_STATUS_OK);
  // STOP polls the trace hardware on the queue. A wrong register would hang the
  // queue and with it the device, so tables that never ran stay out of the
  // default run.
  if ((layout.flags & AMDF_GPU_TRACE_LAYOUT_FLAG_VERIFIED) == 0) {
    GTEST_SKIP() << "trace registers never ran on this stepping";
  }

  constexpr uint32_t kGridSize = 16384;
  constexpr uint64_t kGridByteLength = kGridSize * sizeof(uint32_t);
  constexpr uint8_t kFill = 0xa5;
  GpuMemory* input = nullptr;
  GpuMemory* output = nullptr;
  GpuMemory* arguments = nullptr;
  GpuMemory* storage = nullptr;
  GpuMemory* completion = nullptr;
  GpuMemory* sequences = nullptr;
  ASSERT_NO_FATAL_FAILURE(
      CreateMemory(AMDF_MEMORY_ACCESS_READ, kGridByteLength, &input));
  ASSERT_NO_FATAL_FAILURE(
      CreateMemory(AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE,
                   kGridByteLength, &output));
  ASSERT_NO_FATAL_FAILURE(
      CreateMemory(AMDF_MEMORY_ACCESS_READ, 4096, &arguments));
  ASSERT_NO_FATAL_FAILURE(
      CreateMemory(AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE,
                   layout.storage_byte_length, &storage));
  ASSERT_NO_FATAL_FAILURE(CreateMemory(
      AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE, 4096, &completion));
  std::memset(input->host.pointer, 0, input->info.byte_length);
  std::memset(output->host.pointer, 0, output->info.byte_length);
  std::memset(arguments->host.pointer, 0, arguments->info.byte_length);
  std::memset(storage->host.pointer, kFill, storage->info.byte_length);
  std::memset(completion->host.pointer, 0, completion->info.byte_length);
  const kernels::transform::Arguments payload = {
      input->device_address, output->device_address, kGridSize, 0};
  std::memcpy(arguments->host.pointer, &payload, kernel.arguments.byte_length);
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

  uint32_t word_offsets[AMDF_GPU_TRACE_SEQUENCE_COUNT];
  uint32_t word_counts[AMDF_GPU_TRACE_SEQUENCE_COUNT];
  uint32_t word_count = 0;
  for (uint32_t i = 0; i < AMDF_GPU_TRACE_SEQUENCE_COUNT; ++i) {
    word_offsets[i] = word_count;
    // Room for the padding NOP, then the next 256-byte boundary.
    word_counts[i] = (layout.sequences[i].word_count + 9u) & ~7u;
    word_count += (word_counts[i] + 63u) & ~63u;
  }
  ASSERT_NO_FATAL_FAILURE(
      CreateMemory(AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_EXECUTE,
                   (word_count * sizeof(uint32_t) + 4095ull) & ~4095ull,
                   AMDF_MEMORY_FLAG_HOST_COHERENT, &sequences));
  for (uint32_t i = 0; i < AMDF_GPU_TRACE_SEQUENCE_COUNT; ++i) {
    const uint32_t encoded = layout.sequences[i].word_count;
    std::vector<uint32_t> words(word_counts[i]);
    ASSERT_EQ(
        profiling_->trace_layout_encode(&layout, i, 0, encoded, words.data()),
        AMDF_STATUS_OK);
    std::vector<amdf_gpu_trace_relocation_t> relocations(
        layout.sequences[i].relocation_count);
    ASSERT_EQ(profiling_->trace_layout_query_relocations(
                  &layout, i, static_cast<uint32_t>(relocations.size()),
                  relocations.data()),
              AMDF_STATUS_OK);
    for (const amdf_gpu_trace_relocation_t& relocation : relocations) {
      words[relocation.word_offset] =
          relocation.base + static_cast<uint32_t>((storage->device_address +
                                                   relocation.byte_offset) >>
                                                  relocation.shift);
    }
    Pm4CommandWriter padding(words.data() + encoded, *pm4_profile_);
    padding.Noop(word_counts[i] - encoded);
    std::memcpy(
        static_cast<uint32_t*>(sequences->host.pointer) + word_offsets[i],
        words.data(), words.size() * sizeof(uint32_t));
  }

  // Shader clocks are gated between dispatches without a stable state. Tracing
  // still works when another process already holds one.
  amdf_gpu_clock_lease_t* lease = nullptr;
  const amdf_status_t lease_status =
      profiling_->clock_lease_create(device_, &lease);
  if (!amdf_status_is_ok(lease_status)) {
    ASSERT_EQ(lease_status, amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EBUSY));
  }
  RecordProperty("stable_clocks", lease != nullptr);

  GpuCommandQueue* queue = nullptr;
  ASSERT_NO_FATAL_FAILURE(CreateQueue(&queue));
  Pm4CommandWriter commands(queue->words().data(), *pm4_profile_);
  const auto call = [&](uint32_t sequence) {
    commands.CallIndirectBuffer(
        sequences->device_address + word_offsets[sequence] * sizeof(uint32_t),
        word_counts[sequence]);
  };
  commands.SystemBarrier();
  call(AMDF_GPU_TRACE_SEQUENCE_START);
  commands.BindCompute(program, arguments->device_address,
                       family_.format_features);
  commands.Dispatch(program, kGridSize, 1, 1);
  call(AMDF_GPU_TRACE_SEQUENCE_STOP);
  commands.SystemBarrier();
  commands.WriteData32(completion->device_address, 1);
  commands.PadToEightWords();
  ASSERT_LE(commands.word_count(), queue->words().size());
  ASSERT_NO_FATAL_FAILURE(
      queue->Publish(api_, gpu_api_, commands.word_count()));
  ASSERT_TRUE(GpuWaitEqual<uint32_t>(
      reinterpret_cast<uintptr_t>(completion->host.pointer), 1));
  ASSERT_NO_FATAL_FAILURE(queue->WaitRetired(api_));
  if (lease != nullptr) {
    EXPECT_EQ(profiling_->clock_lease_destroy(lease), AMDF_STATUS_OK);
  }

  std::vector<amdf_gpu_trace_result_t> results(layout.engine_count);
  ASSERT_EQ(profiling_->trace_layout_decode(
                &layout, storage->device_address, storage->host.pointer,
                layout.engine_count, results.data()),
            AMDF_STATUS_OK);
  const auto* host = static_cast<const uint8_t*>(storage->host.pointer);
  uint64_t longest = 0;
  for (uint32_t i = 0; i < layout.engine_count; ++i) {
    const amdf_gpu_trace_result_t& result = results[i];
    SCOPED_TRACE(testing::Message()
                 << "engine " << layout.engines[i].shader_engine << " status 0x"
                 << std::hex << result.native_status);
    const std::string prefix =
        "engine" + std::to_string(layout.engines[i].shader_engine);
    RecordProperty(prefix + "_bytes", std::to_string(result.byte_length));
    RecordProperty(prefix + "_dropped", std::to_string(result.dropped_count));
    EXPECT_EQ(result.flags, uint32_t{AMDF_GPU_TRACE_RESULT_FLAG_FINISHED});
    EXPECT_EQ(result.dropped_count, 0u);
    // The hardware wrote what the pointer claims, and nothing near the end.
    const uint8_t* trace = host + layout.engines[i].byte_offset;
    ASSERT_GT(result.byte_length, 0u);
    ASSERT_LT(result.byte_length, layout.engine_byte_length / 2);
    const std::vector<uint8_t> untouched(32, kFill);
    EXPECT_NE(std::memcmp(trace, untouched.data(), untouched.size()), 0);
    EXPECT_NE(std::memcmp(trace + result.byte_length - untouched.size(),
                          untouched.data(), untouched.size()),
              0);
    EXPECT_EQ(std::memcmp(trace + layout.engine_byte_length - untouched.size(),
                          untouched.data(), untouched.size()),
              0);
    longest = result.byte_length > longest ? result.byte_length : longest;
  }
  // An idle engine still writes a header. Executed waves need more than that.
  EXPECT_GT(longest, 1024u);
}

}  // namespace
