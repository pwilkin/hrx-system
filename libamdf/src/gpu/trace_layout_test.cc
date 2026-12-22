// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/gpu/trace_layout.h"

#include <cstring>
#include <vector>

#include "gtest/gtest.h"

namespace {

constexpr uint32_t kGuard = 0xd8c37f91;
constexpr uint32_t kUconfig = 0xc0017900;
constexpr uint32_t kGraphicsIndex = 0x00000200;
constexpr uint32_t kCopy = 0xc0044000;
constexpr uint32_t kCopyControl = 0x00100204;
constexpr uint64_t kAddress = UINT64_C(0x0000723456789000);
constexpr uint64_t kEngineLength = 1024 * 1024;

constexpr amdf_gpu_counter_target_t kGfx1100 = {11, 0, 0};
constexpr amdf_gpu_counter_target_t kGfx1151 = {11, 5, 1};
constexpr amdf_gpu_counter_target_t kGfx1201 = {12, 0, 1};

// Two engines. Processor 0 of the second engine's first array was harvested.
amdf_gpu_umd_shader_topology_t Topology() {
  amdf_gpu_umd_shader_topology_t topology = {};
  topology.shader_engine_count = 2;
  topology.shader_array_count = 2;
  topology.compute_unit_masks[0][0] = 0x33f;
  topology.compute_unit_masks[0][1] = 0x3ff;
  topology.compute_unit_masks[1][0] = 0x3cc;
  topology.compute_unit_masks[1][1] = 0x3ff;
  return topology;
}

amdf_gpu_trace_selection_t Selection() {
  amdf_gpu_trace_selection_t selection = {};
  selection.type = AMDF_STRUCTURE_TYPE_GPU_TRACE_SELECTION;
  selection.structure_size = sizeof(selection);
  selection.workgroup_processor = AMDF_GPU_TRACE_PROCESSOR_FIRST_ACTIVE;
  selection.engine_byte_length = kEngineLength;
  return selection;
}

amdf_gpu_trace_layout_t EmptyLayout() {
  amdf_gpu_trace_layout_t layout = {};
  layout.type = AMDF_STRUCTURE_TYPE_GPU_TRACE_LAYOUT;
  layout.structure_size = sizeof(layout);
  return layout;
}

amdf_gpu_trace_layout_t Layout(amdf_gpu_counter_target_t target,
                               const amdf_gpu_trace_selection_t& selection) {
  const amdf_gpu_umd_shader_topology_t topology = Topology();
  amdf_gpu_trace_layout_t layout = EmptyLayout();
  EXPECT_EQ(
      amdf_gpu_trace_layout_initialize(target, &topology, &selection, &layout),
      AMDF_STATUS_OK);
  return layout;
}

// Encodes one sequence into exact storage with a guard behind it.
std::vector<uint32_t> Encode(const amdf_gpu_trace_layout_t& layout,
                             amdf_gpu_trace_sequence_t sequence,
                             uint64_t address) {
  const uint32_t word_count = layout.sequences[sequence].word_count;
  std::vector<uint32_t> words(word_count + 1, kGuard);
  EXPECT_EQ(amdf_gpu_trace_layout_encode(&layout, sequence, address, word_count,
                                         words.data()),
            AMDF_STATUS_OK);
  EXPECT_EQ(words.back(), kGuard);
  words.pop_back();
  return words;
}

TEST(TraceLayoutTest, PlansOneBufferPerEngine) {
  const amdf_gpu_trace_layout_t layout = Layout(kGfx1151, Selection());
  EXPECT_EQ(layout.engine_count, 2u);
  EXPECT_EQ(layout.address_alignment, 4096u);
  EXPECT_EQ(layout.storage_byte_length, 4096 + 2 * kEngineLength);
  EXPECT_EQ(layout.engine_byte_length, kEngineLength);
  EXPECT_EQ(layout.engines[0].shader_engine, 0u);
  EXPECT_EQ(layout.engines[0].workgroup_processor, 0u);
  EXPECT_EQ(layout.engines[0].byte_offset, 4096u);
  // The harvested processor is not the default.
  EXPECT_EQ(layout.engines[1].shader_engine, 1u);
  EXPECT_EQ(layout.engines[1].workgroup_processor, 1u);
  EXPECT_EQ(layout.engines[1].byte_offset, 4096 + kEngineLength);
}

TEST(TraceLayoutTest, SelectsOneEngineAndProcessor) {
  amdf_gpu_trace_selection_t selection = Selection();
  selection.shader_engine_mask = 2;
  selection.workgroup_processor = 4;
  selection.simd = 3;
  const amdf_gpu_trace_layout_t layout = Layout(kGfx1151, selection);
  EXPECT_EQ(layout.engine_count, 1u);
  EXPECT_EQ(layout.simd, 3u);
  EXPECT_EQ(layout.engines[0].shader_engine, 1u);
  EXPECT_EQ(layout.engines[0].workgroup_processor, 4u);
  EXPECT_EQ(layout.engines[0].byte_offset, 4096u);
  EXPECT_EQ(layout.storage_byte_length, 4096 + kEngineLength);
  // The first select after the flush and the event control names engine 1.
  EXPECT_EQ(Encode(layout, AMDF_GPU_TRACE_SEQUENCE_START, kAddress)[7],
            0x40010000u);
}

TEST(TraceLayoutTest, Gfx115StartReadsTheControlAndWritesItLast) {
  amdf_gpu_trace_selection_t selection = Selection();
  selection.workgroup_processor = 4;
  selection.simd = 1;
  const amdf_gpu_trace_layout_t layout = Layout(kGfx1151, selection);
  EXPECT_EQ(Encode(layout, AMDF_GPU_TRACE_SEQUENCE_START, kAddress),
            (std::vector<uint32_t>{
                // Join earlier compute work.
                0xc0004600, 0x80000407,
                // SPI_CONFIG_CNTL with the SQG event bits.
                kUconfig, 0x00000440, 0xc362c688,
                // Engine 0: select and copy of the previous control.
                kUconfig, kGraphicsIndex, 0x40000000,  //
                kCopy, kCopyControl, 0xd9ec, 0, 0x5678900c, 0x00007234,
                // Size with the high page bits, base, mask, token mask and
                // control.
                kUconfig, 0x000019e9, 0x00010007,  //
                kUconfig, 0x000019e8, 0x2345678a,  //
                kUconfig, 0x000019ed, 0x00015441,  //
                kUconfig, 0x000019ee, 0x003f0683,  //
                kUconfig, 0x000019ec, 0x80023d41,
                // Engine 1.
                kUconfig, kGraphicsIndex, 0x40010000,  //
                kCopy, kCopyControl, 0xd9ec, 0, 0x5678901c, 0x00007234,
                kUconfig, 0x000019e9, 0x00010007,  //
                kUconfig, 0x000019e8, 0x2345688a,  //
                kUconfig, 0x000019ed, 0x00015441,  //
                kUconfig, 0x000019ee, 0x003f0683,  //
                kUconfig, 0x000019ec, 0x80023d41,
                // Broadcast, then COMPUTE_THREAD_TRACE_ENABLE.
                kUconfig, kGraphicsIndex, 0xe0000000,  //
                0xc0017602, 0x0000021e, 0x00000001}));
}

TEST(TraceLayoutTest, Gfx115StopWaitsBeforeReadingEachEngine) {
  amdf_gpu_trace_selection_t selection = Selection();
  selection.shader_engine_mask = 2;
  const amdf_gpu_trace_layout_t layout = Layout(kGfx1151, selection);
  EXPECT_EQ(Encode(layout, AMDF_GPU_TRACE_SEQUENCE_STOP, kAddress),
            (std::vector<uint32_t>{
                // Join the traced work, clear the enable, finish.
                0xc0004600, 0x80000407, 0xc0017602, 0x0000021e, 0x00000000,
                0xc0004600, 0x00000037,  //
                kUconfig, kGraphicsIndex, 0x40010000,
                // STATUS.FINISH_DONE != 0.
                0xc0053c00, 4, 0xd9f4, 0, 0, 0x00fff000, 4,
                // Mode off, then STATUS.BUSY == 0.
                kUconfig, 0x000019ec, 0x80023d40,  //
                0xc0053c00, 3, 0xd9f4, 0, 0, 0x02000000, 4,
                // WPTR, STATUS and DROPPED_CNTR.
                kCopy, kCopyControl, 0xd9ef, 0, 0x56789000, 0x00007234,  //
                kCopy, kCopyControl, 0xd9f4, 0, 0x56789004, 0x00007234,  //
                kCopy, kCopyControl, 0xd9fa, 0, 0x56789008, 0x00007234,
                // Broadcast, then SPI_CONFIG_CNTL back to its default.
                kUconfig, kGraphicsIndex, 0xe0000000,  //
                kUconfig, 0x00000440, 0xc062c688}));
}

TEST(TraceLayoutTest, Gfx120SplitsTheBaseAndResetsTheWritePointer) {
  amdf_gpu_trace_selection_t selection = Selection();
  selection.shader_engine_mask = 1;
  selection.workgroup_processor = 4;
  selection.simd = 1;
  const amdf_gpu_trace_layout_t layout = Layout(kGfx1201, selection);
  EXPECT_EQ(Encode(layout, AMDF_GPU_TRACE_SEQUENCE_START, kAddress),
            (std::vector<uint32_t>{
                0xc0004600, 0x80000407,
                // SPI_SQG_EVENT_CTL: top and bottom events.
                kUconfig, 0x00000448, 0x00000003,      //
                kUconfig, kGraphicsIndex, 0x40000000,  //
                kCopy, kCopyControl, 0xd9ec, 0, 0x5678900c, 0x00007234,
                // Size, base low, base high and write pointer.
                kUconfig, 0x000019e6, 0x00000100,      //
                kUconfig, 0x000019e7, 0x2345678a,      //
                kUconfig, 0x000019e8, 0x00000007,      //
                kUconfig, 0x000019ef, 0x00000000,      //
                kUconfig, 0x000019ed, 0x00015441,      //
                kUconfig, 0x000019ee, 0x083f4683,      //
                kUconfig, 0x000019ec, 0x80405d41,      //
                kUconfig, kGraphicsIndex, 0xe0000000,  //
                0xc0017602, 0x0000021e, 0x00000001}));
}

// Patching a sequence encoded for one address gives the sequence of another,
// also when the buffers of one trace cross a 2^44 boundary.
TEST(TraceLayoutTest, RelocationsReproduceEveryAddress) {
  amdf_gpu_trace_selection_t selection = Selection();
  selection.engine_byte_length = AMDF_GPU_TRACE_MAXIMUM_ENGINE_BYTE_LENGTH;
  for (const amdf_gpu_counter_target_t target :
       {kGfx1100, kGfx1151, kGfx1201}) {
    const amdf_gpu_trace_layout_t layout = Layout(target, selection);
    for (uint32_t sequence = 0; sequence < AMDF_GPU_TRACE_SEQUENCE_COUNT;
         ++sequence) {
      SCOPED_TRACE(testing::Message()
                   << target.major << "." << target.minor << "/" << sequence);
      std::vector<amdf_gpu_trace_relocation_t> relocations(
          layout.sequences[sequence].relocation_count);
      ASSERT_EQ(
          amdf_gpu_trace_layout_query_relocations(
              &layout, sequence, static_cast<uint32_t>(relocations.size()),
              relocations.data()),
          AMDF_STATUS_OK);
      std::vector<uint32_t> words = Encode(layout, sequence, 0);
      const uint64_t address = (UINT64_C(5) << 44) - 0x10000000;
      for (size_t i = 0; i < relocations.size(); ++i) {
        const amdf_gpu_trace_relocation_t& relocation = relocations[i];
        if (i != 0) {
          EXPECT_GT(relocation.word_offset, relocations[i - 1].word_offset);
        }
        words[relocation.word_offset] =
            relocation.base +
            static_cast<uint32_t>((address + relocation.byte_offset) >>
                                  relocation.shift);
      }
      EXPECT_EQ(words, Encode(layout, sequence, address));
    }
  }
}

TEST(TraceLayoutTest, DefaultSelectionSkipsEnginesWithoutTheProcessor) {
  amdf_gpu_trace_selection_t selection = Selection();
  selection.workgroup_processor = 2;
  amdf_gpu_trace_layout_t layout = Layout(kGfx1151, selection);
  ASSERT_EQ(layout.engine_count, 1u);
  EXPECT_EQ(layout.engines[0].shader_engine, 0u);

  // The first engine was fused off.
  amdf_gpu_umd_shader_topology_t topology = Topology();
  topology.compute_unit_masks[0][0] = 0;
  topology.compute_unit_masks[0][1] = 0;
  selection = Selection();
  layout = EmptyLayout();
  ASSERT_EQ(amdf_gpu_trace_layout_initialize(kGfx1151, &topology, &selection,
                                             &layout),
            AMDF_STATUS_OK);
  ASSERT_EQ(layout.engine_count, 1u);
  EXPECT_EQ(layout.engines[0].shader_engine, 1u);
  EXPECT_EQ(layout.engines[0].workgroup_processor, 1u);
}

TEST(TraceLayoutTest, OnlyVerifiedSteppingsAreFlagged) {
  // No other stepping of a generation ran, and all of them encode the same.
  const amdf_gpu_trace_layout_t reference = Layout(kGfx1151, Selection());
  EXPECT_NE(reference.flags & AMDF_GPU_TRACE_LAYOUT_FLAG_VERIFIED, 0u);
  for (const amdf_gpu_counter_target_t target :
       {amdf_gpu_counter_target_t{11, 5, 0},
        amdf_gpu_counter_target_t{11, 5, 3},
        amdf_gpu_counter_target_t{11, 5, 40}}) {
    const amdf_gpu_trace_layout_t layout = Layout(target, Selection());
    EXPECT_EQ(layout.flags & AMDF_GPU_TRACE_LAYOUT_FLAG_VERIFIED, 0u);
    EXPECT_EQ(Encode(layout, AMDF_GPU_TRACE_SEQUENCE_START, kAddress),
              Encode(reference, AMDF_GPU_TRACE_SEQUENCE_START, kAddress));
  }
  EXPECT_EQ(Layout(kGfx1100, Selection()).flags, 0u);
  EXPECT_EQ(Layout(kGfx1201, Selection()).flags, 0u);
}

TEST(TraceLayoutTest, RejectsWhatTheHardwareCannotProgram) {
  const amdf_gpu_umd_shader_topology_t topology = Topology();
  const amdf_gpu_trace_layout_t untouched = EmptyLayout();
  const auto expect = [&](amdf_gpu_counter_target_t target,
                          const amdf_gpu_trace_selection_t& selection,
                          amdf_status_code_t code) {
    amdf_gpu_trace_layout_t layout = untouched;
    EXPECT_EQ(amdf_gpu_trace_layout_initialize(target, &topology, &selection,
                                               &layout),
              amdf_make_api_status(code));
    EXPECT_EQ(std::memcmp(&layout, &untouched, sizeof(layout)), 0);
  };
  for (const amdf_gpu_counter_target_t target :
       {amdf_gpu_counter_target_t{9, 4, 3}, amdf_gpu_counter_target_t{10, 3, 0},
        amdf_gpu_counter_target_t{11, 7, 0},
        amdf_gpu_counter_target_t{12, 5, 0}}) {
    expect(target, Selection(), AMDF_STATUS_CODE_UNSUPPORTED);
  }
  amdf_gpu_trace_selection_t selection = Selection();
  selection.shader_engine_mask = 4;
  expect(kGfx1151, selection, AMDF_STATUS_CODE_NOT_FOUND);
  // Active in the first engine only.
  selection = Selection();
  selection.workgroup_processor = 2;
  selection.shader_engine_mask = 3;
  expect(kGfx1151, selection, AMDF_STATUS_CODE_NOT_FOUND);
  selection.shader_engine_mask = 1;
  EXPECT_EQ(Layout(kGfx1151, selection).engine_count, 1u);
  // Active in no engine.
  selection.shader_engine_mask = 0;
  selection.workgroup_processor = 9;
  expect(kGfx1151, selection, AMDF_STATUS_CODE_NOT_FOUND);
  selection = Selection();
  selection.simd = 4;
  expect(kGfx1151, selection, AMDF_STATUS_CODE_INVALID_ARGUMENT);
  for (const uint64_t length :
       {AMDF_GPU_TRACE_MINIMUM_ENGINE_BYTE_LENGTH - 4096,
        AMDF_GPU_TRACE_MAXIMUM_ENGINE_BYTE_LENGTH + 4096,
        kEngineLength + 512}) {
    selection = Selection();
    selection.engine_byte_length = length;
    expect(kGfx1151, selection, AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
}

TEST(TraceLayoutTest, RejectsUnusableStorageWithoutWriting) {
  const amdf_gpu_trace_layout_t layout = Layout(kGfx1151, Selection());
  const uint32_t word_count =
      layout.sequences[AMDF_GPU_TRACE_SEQUENCE_START].word_count;
  std::vector<uint32_t> words(word_count, kGuard);
  for (const uint64_t address :
       {kAddress + 2048, UINT64_C(1) << 48, (UINT64_C(1) << 48) - 4096}) {
    EXPECT_EQ(
        amdf_gpu_trace_layout_encode(&layout, AMDF_GPU_TRACE_SEQUENCE_START,
                                     address, word_count, words.data()),
        amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT));
  }
  EXPECT_EQ(
      amdf_gpu_trace_layout_encode(&layout, AMDF_GPU_TRACE_SEQUENCE_START,
                                   kAddress, word_count - 1, words.data()),
      amdf_make_api_status(AMDF_STATUS_CODE_BUFFER_TOO_SMALL));
  EXPECT_EQ(amdf_gpu_trace_layout_encode(&layout, AMDF_GPU_TRACE_SEQUENCE_COUNT,
                                         kAddress, word_count, words.data()),
            amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT));
  EXPECT_EQ(words, std::vector<uint32_t>(word_count, kGuard));
  amdf_gpu_trace_relocation_t relocation = {};
  EXPECT_EQ(amdf_gpu_trace_layout_query_relocations(
                &layout, AMDF_GPU_TRACE_SEQUENCE_START, 1, &relocation),
            amdf_make_api_status(AMDF_STATUS_CODE_BUFFER_TOO_SMALL));
  EXPECT_EQ(relocation.byte_offset, 0u);
}

TEST(TraceLayoutTest, DecodesExtentAndLoss) {
  const amdf_gpu_trace_layout_t layout = Layout(kGfx1151, Selection());
  amdf_gpu_trace_result_t results[2] = {};
  // Engine 0 finished cleanly. Engine 1 filled its buffer, dropped tokens and
  // reported a write error, and another collector had left tracing on.
  const uint32_t mixed[] = {0x00000076, 0x90008000, 0,     0x80023d40,
                            0x00007fff, 0x91008000, 41268, 0x80023d41};
  ASSERT_EQ(amdf_gpu_trace_layout_decode(&layout, kAddress, mixed, 2, results),
            AMDF_STATUS_OK);
  EXPECT_EQ(results[0].flags, uint32_t{AMDF_GPU_TRACE_RESULT_FLAG_FINISHED});
  EXPECT_EQ(results[0].byte_length, 0x76u * 32);
  EXPECT_EQ(results[0].dropped_count, 0u);
  EXPECT_EQ(results[0].native_status, 0x90008000u);
  EXPECT_EQ(results[1].flags,
            uint32_t{AMDF_GPU_TRACE_RESULT_FLAG_FINISHED |
                     AMDF_GPU_TRACE_RESULT_FLAG_BUFFER_FULL |
                     AMDF_GPU_TRACE_RESULT_FLAG_WRITE_ERROR |
                     AMDF_GPU_TRACE_RESULT_FLAG_FOREIGN_STATE});
  EXPECT_EQ(results[1].byte_length, UINT64_C(0x7fff) * 32);
  EXPECT_EQ(results[1].dropped_count, 41268u);

  // A pointer past the buffer never yields bytes outside it.
  const uint32_t wild[] = {0x1fffffff, 0, 0, 0, 0, 0, 0, 0};
  ASSERT_EQ(amdf_gpu_trace_layout_decode(&layout, kAddress, wild, 2, results),
            AMDF_STATUS_OK);
  EXPECT_EQ(results[0].byte_length, kEngineLength);
  EXPECT_EQ(results[0].flags, uint32_t{AMDF_GPU_TRACE_RESULT_FLAG_BUFFER_FULL});
  EXPECT_EQ(results[1].byte_length, 0u);
  EXPECT_EQ(amdf_gpu_trace_layout_decode(&layout, kAddress, wild, 1, results),
            amdf_make_api_status(AMDF_STATUS_CODE_BUFFER_TOO_SMALL));
}

TEST(TraceLayoutTest, Gfx110WritePointersCountFromTheBuffer) {
  const amdf_gpu_trace_layout_t layout = Layout(kGfx1100, Selection());
  const amdf_gpu_trace_layout_t gfx115 = Layout(kGfx1151, Selection());
  EXPECT_EQ(Encode(layout, AMDF_GPU_TRACE_SEQUENCE_START, kAddress),
            Encode(gfx115, AMDF_GPU_TRACE_SEQUENCE_START, kAddress));
  // The second buffer's low pointer bits wrap to zero inside the buffer.
  const uint64_t address = (UINT64_C(1) << 34) - 4096 - kEngineLength - 0x10000;
  const auto pointer = [&](uint32_t engine, uint32_t offset) {
    return static_cast<uint32_t>(
        ((address + layout.engines[engine].byte_offset) / 32 + offset) &
        0x1fffffff);
  };
  const uint32_t records[] = {pointer(0, 0),     0x90008000, 0, 0,  //
                              pointer(1, 0x810), 0x90008000, 0, 0};
  EXPECT_EQ(records[4], 0x10u);
  amdf_gpu_trace_result_t results[2] = {};
  ASSERT_EQ(amdf_gpu_trace_layout_decode(&layout, address, records, 2, results),
            AMDF_STATUS_OK);
  // Nothing written reads as nothing, not as the base address.
  EXPECT_EQ(results[0].byte_length, 0u);
  EXPECT_EQ(results[1].byte_length, 0x810u * 32);
}

}  // namespace
