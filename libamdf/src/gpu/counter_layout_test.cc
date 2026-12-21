// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/gpu/counter_layout.h"

#include <cstring>
#include <string>
#include <vector>

#include "gtest/gtest.h"

namespace {

constexpr uint32_t kGuard = 0xd8c37f91;
constexpr uint32_t kFlush = 0xc0004600;
constexpr uint32_t kFlushEvent = 0x80000407;
constexpr uint32_t kUconfig = 0xc0017900;
constexpr uint32_t kShaderRegister = 0xc0017602;
constexpr uint32_t kPerfcountEnable = (0xb82c - 0xb000) >> 2;
constexpr uint32_t kCopy = 0xc0044000;
// Performance-register source, TC/L2 destination, write confirmation.
constexpr uint32_t kCopyControl = 0x00100204;
constexpr uint32_t kBroadcast = 0xe0000000;

constexpr amdf_gpu_counter_target_t kGfx1151 = {11, 5, 1};
constexpr amdf_gpu_counter_target_t kGfx1201 = {12, 0, 1};

constexpr uint32_t Register(uint32_t address) {
  return (address - 0x30000) >> 2;
}

// Two engines of two arrays. Engine 0 array 1 lost processor 1; engine 1 has a
// processor with one remaining unit.
amdf_gpu_umd_shader_topology_t Topology() {
  amdf_gpu_umd_shader_topology_t topology = {};
  topology.shader_engine_count = 2;
  topology.shader_array_count = 2;
  topology.compute_unit_masks[0][0] = 0x3;
  topology.compute_unit_masks[0][1] = 0x33;
  topology.compute_unit_masks[1][0] = 0x4;
  return topology;
}

amdf_gpu_counter_layout_t EmptyLayout() {
  amdf_gpu_counter_layout_t layout = {};
  layout.type = AMDF_STRUCTURE_TYPE_GPU_COUNTER_LAYOUT;
  layout.structure_size = sizeof(layout);
  return layout;
}

amdf_gpu_counter_layout_t Layout(amdf_gpu_counter_target_t target,
                                 std::vector<amdf_gpu_counter_id_t> ids) {
  const amdf_gpu_umd_shader_topology_t topology = Topology();
  amdf_gpu_counter_layout_t layout = EmptyLayout();
  EXPECT_EQ(amdf_gpu_counter_layout_initialize(
                target, &topology, static_cast<uint32_t>(ids.size()),
                ids.data(), &layout),
            AMDF_STATUS_OK);
  return layout;
}

// Encodes one sequence into exact storage with a guard behind it.
std::vector<uint32_t> Encode(const amdf_gpu_counter_layout_t& layout,
                             amdf_gpu_counter_sequence_t sequence,
                             uint64_t address) {
  const uint32_t word_count = layout.sequences[sequence].word_count;
  std::vector<uint32_t> words(word_count + 1, kGuard);
  EXPECT_EQ(amdf_gpu_counter_layout_encode(&layout, sequence, address,
                                           word_count, words.data()),
            AMDF_STATUS_OK);
  EXPECT_EQ(words.back(), kGuard);
  words.pop_back();
  return words;
}

std::vector<amdf_gpu_counter_relocation_t> Relocations(
    const amdf_gpu_counter_layout_t& layout,
    amdf_gpu_counter_sequence_t sequence) {
  std::vector<amdf_gpu_counter_relocation_t> relocations(
      layout.sequences[sequence].relocation_count);
  EXPECT_EQ(amdf_gpu_counter_layout_query_relocations(
                &layout, sequence, static_cast<uint32_t>(relocations.size()),
                relocations.data()),
            AMDF_STATUS_OK);
  return relocations;
}

TEST(CounterCatalogTest, DescribesEveryCounterOfTheDevice) {
  const amdf_gpu_umd_shader_topology_t topology = Topology();
  uint32_t count = 0;
  ASSERT_EQ(amdf_gpu_counter_catalog_enumerate(kGfx1151, &topology, 0, nullptr,
                                               &count),
            AMDF_STATUS_OK);
  ASSERT_EQ(count, 12u);
  std::vector<amdf_gpu_counter_info_t> infos(count);
  ASSERT_EQ(amdf_gpu_counter_catalog_enumerate(kGfx1151, &topology, count,
                                               infos.data(), &count),
            AMDF_STATUS_OK);
  const uint32_t events[] = {0x14, 0x15, 0x16, 0x18, 0x10, 0x11,
                             0x0f, 0x0d, 0x04, 0x3e, 0x3a, 0x30};
  for (uint32_t i = 0; i < count; ++i) {
    SCOPED_TRACE(infos[i].name);
    EXPECT_EQ(infos[i].id, i + 1);
    EXPECT_EQ(infos[i].native_event, events[i]);
    const bool engine = i < 8;
    EXPECT_EQ(infos[i].scope, engine
                                  ? AMDF_GPU_COUNTER_SCOPE_SHADER_ENGINE
                                  : AMDF_GPU_COUNTER_SCOPE_WORKGROUP_PROCESSOR);
    EXPECT_STREQ(infos[i].block_name, engine ? "SQG" : "SQ");
    EXPECT_EQ(infos[i].instance_count, engine ? 2u : 4u);
    EXPECT_EQ(infos[i].bit_count, engine ? 64u : 32u);
    EXPECT_EQ(infos[i].simultaneous_count, engine ? 8u : 4u);
    // Cycle and context-save events had no predicted count to match.
    const bool unpredicted = i >= 4 && i < 8;
    EXPECT_EQ(infos[i].flags,
              unpredicted ? 0u : uint32_t{AMDF_GPU_COUNTER_FLAG_VERIFIED});
    EXPECT_EQ(infos[i].unit, i >= 4 && i < 7
                                 ? AMDF_GPU_COUNTER_UNIT_SHADER_CYCLES
                                 : AMDF_GPU_COUNTER_UNIT_COUNT);
  }
}

TEST(CounterCatalogTest, ShortCapacityWritesAPrefix) {
  const amdf_gpu_umd_shader_topology_t topology = Topology();
  amdf_gpu_counter_info_t infos[3] = {};
  uint32_t count = 0;
  EXPECT_EQ(
      amdf_gpu_counter_catalog_enumerate(kGfx1151, &topology, 2, infos, &count),
      amdf_make_api_status(AMDF_STATUS_CODE_BUFFER_TOO_SMALL));
  EXPECT_EQ(count, 12u);
  EXPECT_EQ(infos[1].id, AMDF_GPU_COUNTER_ID_SQG_WAVES_32);
  EXPECT_EQ(infos[2].id, AMDF_GPU_COUNTER_ID_NONE);
}

TEST(CounterCatalogTest, OnlyTheExercisedSteppingIsVerified) {
  const amdf_gpu_umd_shader_topology_t topology = Topology();
  for (const amdf_gpu_counter_target_t target :
       {amdf_gpu_counter_target_t{11, 5, 0},
        {11, 5, 2},
        {11, 5, 40},
        {11, 0, 1},
        {12, 0, 0},
        kGfx1201}) {
    std::vector<amdf_gpu_counter_info_t> infos(12);
    uint32_t count = 0;
    ASSERT_EQ(amdf_gpu_counter_catalog_enumerate(target, &topology, 12,
                                                 infos.data(), &count),
              AMDF_STATUS_OK);
    for (const auto& info : infos) {
      EXPECT_EQ(info.flags, 0u) << target.major << "." << target.minor << "."
                                << target.stepping << " " << info.name;
    }
  }
}

TEST(CounterCatalogTest, GenerationsWithoutATableAreUnsupported) {
  const amdf_gpu_umd_shader_topology_t topology = Topology();
  const amdf_gpu_counter_id_t id = AMDF_GPU_COUNTER_ID_SQG_WAVES;
  for (const amdf_gpu_counter_target_t target :
       {amdf_gpu_counter_target_t{9, 4, 3},
        {10, 3, 0},
        {11, 7, 0},
        {12, 5, 0},
        {13, 0, 0}}) {
    uint32_t count = 77;
    EXPECT_EQ(amdf_gpu_counter_catalog_enumerate(target, &topology, 0, nullptr,
                                                 &count),
              amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED));
    EXPECT_EQ(count, 77u);
    amdf_gpu_counter_layout_t layout = EmptyLayout();
    EXPECT_EQ(
        amdf_gpu_counter_layout_initialize(target, &topology, 1, &id, &layout),
        amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED));
    EXPECT_EQ(layout.counter_count, 0u);
  }
}

TEST(CounterLayoutTest, PlacesValuesInRequestOrder) {
  const auto layout = Layout(
      kGfx1151, {AMDF_GPU_COUNTER_ID_SQ_WAVES, AMDF_GPU_COUNTER_ID_SQG_ITEMS,
                 AMDF_GPU_COUNTER_ID_SQ_INSTS_ALL});
  ASSERT_EQ(layout.counter_count, 3u);
  EXPECT_EQ(layout.counters[0].value_offset, 0u);
  EXPECT_EQ(layout.counters[0].value_count, 4u);
  EXPECT_EQ(layout.counters[0].slot, 0u);
  EXPECT_EQ(layout.counters[1].value_offset, 4u);
  EXPECT_EQ(layout.counters[1].value_count, 2u);
  EXPECT_EQ(layout.counters[1].slot, 0u);
  EXPECT_EQ(layout.counters[2].value_offset, 6u);
  EXPECT_EQ(layout.counters[2].value_count, 4u);
  EXPECT_EQ(layout.counters[2].slot, 1u);
  EXPECT_EQ(layout.value_count, 10u);
  EXPECT_EQ(layout.sample_byte_length, 80u);
  EXPECT_EQ(layout.state_byte_length, 12u);
  // Physical indices keep the hole of the harvested processor.
  ASSERT_EQ(layout.processor_count, 4u);
  const uint8_t expected[4][3] = {{0, 0, 0}, {0, 1, 0}, {0, 1, 2}, {1, 0, 1}};
  for (uint32_t i = 0; i < 4; ++i) {
    EXPECT_EQ(layout.processors[i].shader_engine, expected[i][0]) << i;
    EXPECT_EQ(layout.processors[i].shader_array, expected[i][1]) << i;
    EXPECT_EQ(layout.processors[i].workgroup_processor, expected[i][2]) << i;
  }
}

TEST(CounterLayoutTest, RejectsSelectionsWithoutChangingTheOutput) {
  const amdf_gpu_umd_shader_topology_t topology = Topology();
  const amdf_gpu_counter_layout_t empty = EmptyLayout();
  const auto expect_failure = [&](std::vector<amdf_gpu_counter_id_t> ids,
                                  amdf_status_code_t code) {
    amdf_gpu_counter_layout_t layout = empty;
    EXPECT_EQ(amdf_gpu_counter_layout_initialize(
                  kGfx1151, &topology, static_cast<uint32_t>(ids.size()),
                  ids.data(), &layout),
              amdf_make_api_status(code));
    EXPECT_EQ(std::memcmp(&layout, &empty, sizeof(layout)), 0);
  };
  expect_failure({}, AMDF_STATUS_CODE_INVALID_ARGUMENT);
  expect_failure({AMDF_GPU_COUNTER_ID_SQG_WAVES, AMDF_GPU_COUNTER_ID_SQ_WAVES,
                  AMDF_GPU_COUNTER_ID_SQG_WAVES},
                 AMDF_STATUS_CODE_INVALID_ARGUMENT);
  expect_failure({AMDF_GPU_COUNTER_ID_NONE}, AMDF_STATUS_CODE_NOT_FOUND);
  expect_failure({13}, AMDF_STATUS_CODE_NOT_FOUND);
  expect_failure(std::vector<amdf_gpu_counter_id_t>(13, 1),
                 AMDF_STATUS_CODE_RESOURCE_EXHAUSTED);
}

TEST(CounterLayoutTest, ProcessorCountersNeedAddressableProcessors) {
  amdf_gpu_umd_shader_topology_t topology = {};
  topology.shader_engine_count = 1;
  topology.shader_array_count = 1;
  amdf_gpu_counter_layout_t layout = EmptyLayout();
  amdf_gpu_counter_id_t id = AMDF_GPU_COUNTER_ID_SQ_WAVES;
  EXPECT_EQ(
      amdf_gpu_counter_layout_initialize(kGfx1151, &topology, 1, &id, &layout),
      amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED));
  id = AMDF_GPU_COUNTER_ID_SQG_WAVES;
  EXPECT_EQ(
      amdf_gpu_counter_layout_initialize(kGfx1151, &topology, 1, &id, &layout),
      AMDF_STATUS_OK);
  EXPECT_EQ(layout.processor_count, 0u);
}

TEST(CounterLayoutTest, StartRecordsStateThenCountsFromZero) {
  const auto layout = Layout(kGfx1151, {AMDF_GPU_COUNTER_ID_SQG_WAVES,
                                        AMDF_GPU_COUNTER_ID_SQ_INSTS_ALL,
                                        AMDF_GPU_COUNTER_ID_SQ_WAVES});
  const std::vector<uint32_t> expected = {
      kFlush, kFlushEvent, kUconfig, Register(0x30800), kBroadcast,
      // Registers another collector may have left, before any write.
      kCopy, kCopyControl, 0x36020 >> 2, 0, 0x12345678, 0x9a,  //
      kCopy, kCopyControl, 0x36760 >> 2, 0, 0x1234567c, 0x9a,  //
      kCopy, kCopyControl, 0x36740 >> 2, 0, 0x12345680, 0x9a,  //
      // Disabled and cleared; stage enables; filters without FORCE_EN.
      kUconfig, Register(0x36020), 0,        //
      kUconfig, Register(0x36780), 0x55,     //
      kUconfig, Register(0x36788), 0x1fffe,  //
      kUconfig, Register(0x36768), 0x1fffe,  //
      // Selects in request order; processor slots use even selects.
      kUconfig, Register(0x36740), 0x14,  //
      kUconfig, Register(0x36700), 0x30,  //
      kUconfig, Register(0x36708), 0x04,  //
      kUconfig, Register(0x36760), 0x55,  //
      kUconfig, Register(0x30800), kBroadcast,
      // Count this queue only.
      kShaderRegister, kPerfcountEnable, 1,  //
      kUconfig, Register(0x36020), 0,        //
      kUconfig, Register(0x36020), 1,        //
      kFlush, kFlushEvent};
  EXPECT_EQ(Encode(layout, AMDF_GPU_COUNTER_SEQUENCE_START,
                   UINT64_C(0x0000009a12345678)),
            expected);
}

TEST(CounterLayoutTest, SampleLatchesAndCopiesEveryInstance) {
  amdf_gpu_umd_shader_topology_t topology = Topology();
  topology.compute_unit_masks[0][1] = 0;
  const amdf_gpu_counter_id_t ids[] = {AMDF_GPU_COUNTER_ID_SQ_WAVES,
                                       AMDF_GPU_COUNTER_ID_SQG_WAVES};
  amdf_gpu_counter_layout_t layout = EmptyLayout();
  ASSERT_EQ(
      amdf_gpu_counter_layout_initialize(kGfx1151, &topology, 2, ids, &layout),
      AMDF_STATUS_OK);
  const std::vector<uint32_t> expected = {
      kFlush, kFlushEvent,                      //
      kUconfig, Register(0x36020), 0x401,       //
      kUconfig, Register(0x30800), kBroadcast,  //
      kFlush, kFlushEvent,
      // Engine values follow the two processor values.
      kUconfig, Register(0x30800), 0x60000000,        //
      kCopy, kCopyControl, 0x34790 >> 2, 0, 0x10, 1,  //
      kCopy, kCopyControl, 0x34794 >> 2, 0, 0x14, 1,  //
      kUconfig, Register(0x30800), 0x60010000,        //
      kCopy, kCopyControl, 0x34790 >> 2, 0, 0x18, 1,  //
      kCopy, kCopyControl, 0x34794 >> 2, 0, 0x1c, 1,  //
      kUconfig, Register(0x30800), 0x00000000,        //
      kCopy, kCopyControl, 0x34700 >> 2, 0, 0x00, 1,  //
      kUconfig, Register(0x30800), 0x00010004,        //
      kCopy, kCopyControl, 0x34700 >> 2, 0, 0x08, 1,  //
      kUconfig, Register(0x30800), kBroadcast};
  EXPECT_EQ(Encode(layout, AMDF_GPU_COUNTER_SEQUENCE_SAMPLE_BEGIN,
                   UINT64_C(0x100000000)),
            expected);
  EXPECT_EQ(Encode(layout, AMDF_GPU_COUNTER_SEQUENCE_SAMPLE_END,
                   UINT64_C(0x100000000)),
            expected);
}

TEST(CounterLayoutTest, Gfx12SamplesReadTheLatchBackOnEveryEngine) {
  const auto layout = Layout(kGfx1201, {AMDF_GPU_COUNTER_ID_SQG_WAVES});
  EXPECT_EQ(layout.counters[0].native_event, 0x13u);
  EXPECT_EQ(layout.sample_byte_length, 24u);
  for (const auto& [sequence, value] :
       {std::pair{AMDF_GPU_COUNTER_SEQUENCE_SAMPLE_BEGIN, 0x00080055u},
        std::pair{AMDF_GPU_COUNTER_SEQUENCE_SAMPLE_END, 0x00000055u}}) {
    std::vector<uint32_t> expected = {
        kFlush,   kFlushEvent,                    //
        kUconfig, Register(0x36020), 0x401,       //
        kUconfig, Register(0x30800), kBroadcast,  //
        kFlush,   kFlushEvent};
    const auto append = [&](std::vector<uint32_t> words) {
      expected.insert(expected.end(), words.begin(), words.end());
    };
    // The toggle is read back before any result is copied. Nothing waits for
    // it, because another queue can change the register at any time.
    for (uint32_t engine = 0; engine < 2; ++engine) {
      append({kUconfig, Register(0x30800), 0x60000000 | (engine << 16),  //
              kUconfig, Register(0x36760), value});
      for (uint32_t i = 0; i < 8; ++i) {
        append({kCopy, kCopyControl, 0x36760 >> 2, 0, 0x1010 + 4 * engine, 0});
      }
    }
    append({kUconfig, Register(0x30800), 0x60000000,                  //
            kCopy,    kCopyControl,      0x34790 >> 2, 0, 0x1000, 0,  //
            kCopy,    kCopyControl,      0x34794 >> 2, 0, 0x1004, 0,  //
            kUconfig, Register(0x30800), 0x60010000,                  //
            kCopy,    kCopyControl,      0x34790 >> 2, 0, 0x1008, 0,  //
            kCopy,    kCopyControl,      0x34794 >> 2, 0, 0x100c, 0,  //
            kUconfig, Register(0x30800), kBroadcast});
    EXPECT_EQ(Encode(layout, sequence, 0x1000), expected);
  }
}

TEST(CounterLayoutTest, StopReturnsEveryRegisterToItsDefault) {
  const auto layout = Layout(
      kGfx1151, {AMDF_GPU_COUNTER_ID_SQG_WAVES, AMDF_GPU_COUNTER_ID_SQ_WAVES});
  const std::vector<uint32_t> expected = {
      kUconfig,        Register(0x30800), kBroadcast,  //
      kUconfig,        Register(0x36020), 2,           //
      kFlush,          kFlushEvent,                    //
      kShaderRegister, kPerfcountEnable,  0,           //
      kUconfig,        Register(0x36020), 0,           //
      kUconfig,        Register(0x36740), 0x1ff,       //
      kUconfig,        Register(0x36700), 0x1ff,       //
      kUconfig,        Register(0x36780), 0,           //
      kUconfig,        Register(0x36760), 0,           //
      kUconfig,        Register(0x36788), 0x1fffe,     //
      kUconfig,        Register(0x36768), 0x1fffe,     //
      kUconfig,        Register(0x30800), kBroadcast};
  // The address is ignored, even a misaligned one.
  EXPECT_EQ(Encode(layout, AMDF_GPU_COUNTER_SEQUENCE_STOP, 3), expected);
}

TEST(CounterLayoutTest, RelocationsNameEveryAddressInTheEncoding) {
  const uint64_t address = UINT64_C(0x00007f12fffffff0);
  for (const amdf_gpu_counter_target_t target : {kGfx1151, kGfx1201}) {
    const auto layout = Layout(
        target,
        {AMDF_GPU_COUNTER_ID_SQG_WAVES, AMDF_GPU_COUNTER_ID_SQ_WAVES,
         AMDF_GPU_COUNTER_ID_SQG_ITEMS, AMDF_GPU_COUNTER_ID_SQ_INSTS_VALU});
    for (uint32_t i = 0; i < AMDF_GPU_COUNTER_SEQUENCE_COUNT; ++i) {
      const std::vector<uint32_t> direct = Encode(layout, i, address);
      std::vector<uint32_t> patched = Encode(layout, i, 0);
      uint32_t previous = 0;
      for (const auto& relocation : Relocations(layout, i)) {
        EXPECT_GT(relocation.word_offset, previous);
        previous = relocation.word_offset;
        // Encoded against zero, the pair holds the offset itself.
        EXPECT_EQ(patched[relocation.word_offset], relocation.byte_offset);
        const uint64_t value = address + relocation.byte_offset;
        patched[relocation.word_offset] = static_cast<uint32_t>(value);
        patched[relocation.word_offset + 1] =
            static_cast<uint32_t>(value >> 32);
      }
      EXPECT_EQ(patched, direct) << "sequence " << i;
    }
  }
}

TEST(CounterLayoutTest, EncodingChecksStorageAndAlignment) {
  const auto layout = Layout(kGfx1151, {AMDF_GPU_COUNTER_ID_SQG_WAVES});
  std::vector<uint32_t> words(256, kGuard);
  const uint32_t word_count =
      layout.sequences[AMDF_GPU_COUNTER_SEQUENCE_SAMPLE_END].word_count;
  EXPECT_EQ(amdf_gpu_counter_layout_encode(&layout,
                                           AMDF_GPU_COUNTER_SEQUENCE_SAMPLE_END,
                                           0, word_count - 1, words.data()),
            amdf_make_api_status(AMDF_STATUS_CODE_BUFFER_TOO_SMALL));
  EXPECT_EQ(
      amdf_gpu_counter_layout_encode(
          &layout, AMDF_GPU_COUNTER_SEQUENCE_SAMPLE_END, 4, 256, words.data()),
      amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT));
  EXPECT_EQ(amdf_gpu_counter_layout_encode(
                &layout, AMDF_GPU_COUNTER_SEQUENCE_COUNT, 0, 256, words.data()),
            amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT));
  EXPECT_EQ(words, std::vector<uint32_t>(256, kGuard));
  amdf_gpu_counter_relocation_t relocation = {77, 77};
  EXPECT_EQ(amdf_gpu_counter_layout_query_relocations(
                &layout, AMDF_GPU_COUNTER_SEQUENCE_SAMPLE_END, 1, &relocation),
            amdf_make_api_status(AMDF_STATUS_CODE_BUFFER_TOO_SMALL));
  EXPECT_EQ(relocation.word_offset, 77u);
}

TEST(CounterLayoutTest, DecodeSubtractsInTheWidthOfEachCounter) {
  const auto layout = Layout(
      kGfx1151, {AMDF_GPU_COUNTER_ID_SQG_ITEMS, AMDF_GPU_COUNTER_ID_SQ_WAVES});
  std::vector<uint64_t> begin(layout.value_count), end(layout.value_count);
  begin[0] = UINT64_C(0xfffffffffffffff0);
  end[0] = 0x10;
  begin[1] = UINT64_C(0x00000001ffffffff);
  end[1] = UINT64_C(0x0000000300000000);
  // Stale high halves of 32-bit values are not part of the count.
  begin[2] = UINT64_C(0xaaaaaaaafffffffe);
  end[2] = UINT64_C(0xbbbbbbbb00000003);
  begin[5] = 7;
  end[5] = 1007;
  std::vector<uint64_t> values(layout.value_count, 99);
  amdf_gpu_counter_decode_flags_t flags = 99;
  uint32_t state[3] = {0, 0, 0x1ff};
  ASSERT_EQ(
      amdf_gpu_counter_layout_decode(&layout, state, begin.data(), end.data(),
                                     layout.value_count, values.data(), &flags),
      AMDF_STATUS_OK);
  EXPECT_EQ(values, (std::vector<uint64_t>{0x20, 0x100000001, 5, 0, 0, 1000}));
  EXPECT_EQ(flags, 0u);

  for (uint32_t i = 0; i < 3; ++i) {
    uint32_t foreign[3] = {0, 0, 0x1ff};
    foreign[i] ^= 1;
    ASSERT_EQ(amdf_gpu_counter_layout_decode(&layout, foreign, begin.data(),
                                             end.data(), layout.value_count,
                                             values.data(), &flags),
              AMDF_STATUS_OK);
    EXPECT_EQ(flags, AMDF_GPU_COUNTER_DECODE_FLAG_FOREIGN_STATE) << i;
  }
  ASSERT_EQ(
      amdf_gpu_counter_layout_decode(&layout, nullptr, begin.data(), end.data(),
                                     layout.value_count, values.data(), &flags),
      AMDF_STATUS_OK);
  EXPECT_EQ(flags, 0u);

  values.assign(layout.value_count, 99);
  flags = 99;
  EXPECT_EQ(amdf_gpu_counter_layout_decode(&layout, state, begin.data(),
                                           end.data(), layout.value_count - 1,
                                           values.data(), &flags),
            amdf_make_api_status(AMDF_STATUS_CODE_BUFFER_TOO_SMALL));
  EXPECT_EQ(values, std::vector<uint64_t>(layout.value_count, 99));
  EXPECT_EQ(flags, 99u);
}

TEST(CounterLayoutTest, DecodeReportsSamplesTheEnginesDidNotConfirm) {
  const auto layout = Layout(kGfx1201, {AMDF_GPU_COUNTER_ID_SQG_WAVES});
  ASSERT_EQ(layout.sample_byte_length, 24u);
  const auto decode = [&](const std::vector<uint32_t>& begin,
                          const std::vector<uint32_t>& end) {
    std::vector<uint64_t> values(layout.value_count);
    amdf_gpu_counter_decode_flags_t flags = 99;
    EXPECT_EQ(amdf_gpu_counter_layout_decode(&layout, nullptr, begin.data(),
                                             end.data(), layout.value_count,
                                             values.data(), &flags),
              AMDF_STATUS_OK);
    EXPECT_EQ(values, (std::vector<uint64_t>{4, 5}));
    return flags;
  };
  const std::vector<uint32_t> begin = {1, 0, 2, 0, 0x80055, 0x80055};
  const std::vector<uint32_t> end = {5, 0, 7, 0, 0x55, 0x55};
  EXPECT_EQ(decode(begin, end), 0u);
  for (uint32_t engine = 0; engine < 2; ++engine) {
    // Still the value from before the sample.
    std::vector<uint32_t> stale = begin;
    stale[4 + engine] = 0x55;
    EXPECT_EQ(decode(stale, end), AMDF_GPU_COUNTER_DECODE_FLAG_UNSYNCHRONIZED);
    // Another queue's STOP.
    stale = end;
    stale[4 + engine] = 0;
    EXPECT_EQ(decode(begin, stale),
              AMDF_GPU_COUNTER_DECODE_FLAG_UNSYNCHRONIZED);
  }
}

}  // namespace
