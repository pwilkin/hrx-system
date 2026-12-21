// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/queue/pm4/capture.h"

#include <algorithm>
#include <cstring>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

constexpr uint64_t kOwnershipAddress = UINT64_C(0x00004444deadbe00);
constexpr uint64_t kResultAddress = UINT64_C(0x00001234fffffff0);

// Each native sequence is a run of marker words around its address pairs, so
// placement and relocation are visible without real counter registers.
uint32_t Marker(amdf_gpu_counter_sequence_t sequence, uint32_t word) {
  return 0xa0000000u | (sequence << 16) | word;
}

amdf_status_t AMDF_CALL Encode(const amdf_gpu_counter_layout_t* layout,
                               amdf_gpu_counter_sequence_t sequence,
                               uint64_t address, uint32_t word_capacity,
                               uint32_t* out_words) {
  const amdf_gpu_counter_sequence_info_t info = layout->sequences[sequence];
  EXPECT_GE(word_capacity, info.word_count);
  for (uint32_t i = 0; i < info.word_count; ++i) {
    out_words[i] = Marker(sequence, i);
  }
  for (uint32_t i = 0; i < info.relocation_count; ++i) {
    const uint64_t value = address + 8 * i;
    out_words[1 + 3 * i] = (uint32_t)value;
    out_words[2 + 3 * i] = (uint32_t)(value >> 32);
  }
  return AMDF_STATUS_OK;
}

amdf_status_t AMDF_CALL
QueryRelocations(const amdf_gpu_counter_layout_t* layout,
                 amdf_gpu_counter_sequence_t sequence, uint32_t capacity,
                 amdf_gpu_counter_relocation_t* out_relocations) {
  EXPECT_GE(capacity, layout->sequences[sequence].relocation_count);
  for (uint32_t i = 0; i < layout->sequences[sequence].relocation_count; ++i) {
    out_relocations[i] = {1 + 3 * i, 8 * i};
  }
  return AMDF_STATUS_OK;
}

// Differences of 64-bit samples; the state record's first word is the flag.
amdf_status_t AMDF_CALL Decode(const amdf_gpu_counter_layout_t* layout,
                               const void* state, const void* begin_sample,
                               const void* end_sample, uint32_t value_capacity,
                               uint64_t* out_values,
                               amdf_gpu_counter_decode_flags_t* out_flags) {
  EXPECT_GE(value_capacity, layout->value_count);
  for (uint32_t i = 0; i < layout->value_count; ++i) {
    uint64_t begin = 0, end = 0;
    memcpy(&begin, (const uint8_t*)begin_sample + 8 * i, 8);
    memcpy(&end, (const uint8_t*)end_sample + 8 * i, 8);
    out_values[i] = end - begin;
  }
  memcpy(out_flags, state, sizeof(*out_flags));
  return AMDF_STATUS_OK;
}

// Executes the memory effects of the packets this layer adds. Native marker
// words are not packets, so callers pass the ranges around them.
class Memory {
 public:
  Memory(uint64_t* ownership, std::vector<uint64_t>* record)
      : ownership_(ownership), record_(record) {}

  void Execute(const uint32_t* words, const uint32_t* end) {
    while (words < end) {
      const uint32_t opcode = (words[0] >> 8) & 0xff;
      const uint32_t count = ((words[0] >> 16) & 0x3fff) + 2;
      if (opcode == 0x40) {
        *Word(words + 4) = *Word(words + 2);
      } else if (opcode == 0x37) {
        memcpy(Word(words + 2), words + 4, (count - 4) * 4);
      } else {
        // The leading compute flush has no memory effect.
        EXPECT_EQ(opcode, 0x46u);
      }
      words += count;
    }
    EXPECT_EQ(words, end);
  }

 private:
  uint64_t* Word(const uint32_t* pair) {
    const uint64_t address = pair[0] | ((uint64_t)pair[1] << 32);
    if (address == kOwnershipAddress) {
      return ownership_;
    }
    EXPECT_GE(address, kResultAddress);
    EXPECT_LT(address, kResultAddress + record_->size() * 8);
    return record_->data() + (address - kResultAddress) / 8;
  }

  uint64_t* ownership_;
  std::vector<uint64_t>* record_;
};

class CaptureTest : public ::testing::Test {
 protected:
  void SetUp() override {
    api_.counter_layout_encode = Encode;
    api_.counter_layout_query_relocations = QueryRelocations;
    api_.counter_layout_decode = Decode;
    layout_.counter_count = 1;
    layout_.value_count = 3;
    layout_.state_byte_length = 12;
    layout_.sample_byte_length = 24;
    layout_.address_alignment = 8;
    layout_.counters[0].id = AMDF_GPU_COUNTER_ID_SQG_WAVES;
    layout_.counters[0].value_count = 3;
    layout_.sequences[AMDF_GPU_COUNTER_SEQUENCE_START] = {9, 2};
    layout_.sequences[AMDF_GPU_COUNTER_SEQUENCE_SAMPLE_BEGIN] = {12, 3};
    layout_.sequences[AMDF_GPU_COUNTER_SEQUENCE_SAMPLE_END] = {12, 3};
    layout_.sequences[AMDF_GPU_COUNTER_SEQUENCE_STOP] = {5, 0};
    IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_capture_program_create(
        &api_, &layout_, kOwnershipAddress, iree_allocator_system(),
        &program_));
    record_.resize(program_->result_length / 8);
  }

  void TearDown() override {
    iree_hal_amd_gpu_pm4_capture_program_free(program_);
  }

  static std::vector<uint32_t> Emit(
      const iree_hal_amd_gpu_pm4_capture_sequence_t& sequence) {
    std::vector<uint32_t> words(sequence.word_count);
    EXPECT_EQ(iree_hal_amd_gpu_pm4_capture_sequence_emit(
                  &sequence, kResultAddress, words.data()),
              words.data() + words.size());
    return words;
  }

  void Begin() {
    const std::vector<uint32_t> words = Emit(program_->begin);
    Memory(&ownership_, &record_)
        .Execute(words.data(), words.data() + words.size() - 21);
  }

  void End() {
    const std::vector<uint32_t> words = Emit(program_->end);
    Memory(&ownership_, &record_)
        .Execute(words.data() + 17, words.data() + words.size());
  }

  uint8_t* Bytes(uint32_t offset) { return (uint8_t*)record_.data() + offset; }

  // Native table with recognizable sequences.
  amdf_gpu_profiling_api_t api_ = {};
  // Plan with odd sizes to expose offset mistakes.
  amdf_gpu_counter_layout_t layout_ = {};
  // Real program under test.
  iree_hal_amd_gpu_pm4_capture_program_t* program_ = nullptr;
  // Device ownership word shared by all intervals.
  uint64_t ownership_ = 0;
  // Host view of one result record.
  std::vector<uint64_t> record_;
};

TEST_F(CaptureTest, NativeSequencesFollowTheRecordAddress) {
  // Header 32, state 12 rounded to 16, then two samples of 24.
  EXPECT_EQ(program_->result_length, 96u);
  const std::vector<uint32_t> begin = Emit(program_->begin);
  const std::vector<uint32_t> end = Emit(program_->end);
  const auto expect_native =
      [](const uint32_t* words, amdf_gpu_counter_sequence_t sequence,
         uint32_t word_count, uint32_t pair_count, uint64_t address) {
        EXPECT_EQ(words[0], Marker(sequence, 0));
        EXPECT_EQ(words[word_count - 1], Marker(sequence, word_count - 1));
        for (uint32_t i = 0; i < pair_count; ++i) {
          EXPECT_EQ(words[1 + 3 * i], (uint32_t)(address + 8 * i));
          EXPECT_EQ(words[2 + 3 * i], (uint32_t)((address + 8 * i) >> 32));
        }
      };
  expect_native(begin.data() + begin.size() - 21,
                AMDF_GPU_COUNTER_SEQUENCE_START, 9, 2, kResultAddress + 32);
  expect_native(begin.data() + begin.size() - 12,
                AMDF_GPU_COUNTER_SEQUENCE_SAMPLE_BEGIN, 12, 3,
                kResultAddress + 48);
  expect_native(end.data(), AMDF_GPU_COUNTER_SEQUENCE_SAMPLE_END, 12, 3,
                kResultAddress + 72);
  expect_native(end.data() + 12, AMDF_GPU_COUNTER_SEQUENCE_STOP, 5, 0, 0);
}

TEST_F(CaptureTest, SkipHeaderCoversEveryWord) {
  for (const auto* sequence : {&program_->begin, &program_->end}) {
    EXPECT_EQ(sequence->skip_header >> 30, 3u);
    EXPECT_EQ((sequence->skip_header >> 8) & 0xff, 0x10u);
    EXPECT_EQ(((sequence->skip_header >> 16) & 0x3fff) + 2,
              sequence->word_count);
    // The first word selects between both headers and is never relocated.
    EXPECT_GT(sequence->fixups[0].word_offset, 0u);
    EXPECT_TRUE(std::is_sorted(sequence->fixups,
                               sequence->fixups + sequence->fixup_count,
                               [](const auto& a, const auto& b) {
                                 return a.word_offset + 1 < b.word_offset;
                               }));
  }
}

TEST_F(CaptureTest, ExclusiveIntervalDecodes) {
  Begin();
  EXPECT_EQ(ownership_, kResultAddress);
  const uint64_t samples[] = {5, 6, 7, 15, 26, 37};
  memcpy(Bytes(48), samples, sizeof(samples));
  End();
  EXPECT_EQ(ownership_, 0u);
  uint64_t values[3] = {};
  bool contended = true;
  IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_capture_program_decode(
      program_, record_.data(), values, &contended));
  EXPECT_FALSE(contended);
  EXPECT_EQ(values[0], 10u);
  EXPECT_EQ(values[1], 20u);
  EXPECT_EQ(values[2], 30u);
}

TEST_F(CaptureTest, OverlappingIntervalsAreContended) {
  uint64_t values[3] = {};
  // Another interval was still open when this one began.
  ownership_ = UINT64_C(0x9000);
  Begin();
  End();
  bool contended = false;
  IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_capture_program_decode(
      program_, record_.data(), values, &contended));
  EXPECT_TRUE(contended);
  // Another interval began, and possibly ended, inside this one.
  for (uint64_t owner : {UINT64_C(0x9000), UINT64_C(0)}) {
    ownership_ = 0;
    Begin();
    ownership_ = owner;
    End();
    contended = false;
    IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_capture_program_decode(
        program_, record_.data(), values, &contended));
    EXPECT_TRUE(contended);
  }
}

TEST_F(CaptureTest, ForeignCollectorIsContended) {
  Begin();
  const uint32_t flags = AMDF_GPU_COUNTER_DECODE_FLAG_FOREIGN_STATE;
  memcpy(Bytes(32), &flags, sizeof(flags));
  End();
  uint64_t values[3] = {};
  bool contended = false;
  IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_capture_program_decode(
      program_, record_.data(), values, &contended));
  EXPECT_TRUE(contended);
}

TEST_F(CaptureTest, UnconfirmedSampleIsDataLoss) {
  Begin();
  const uint32_t flags = AMDF_GPU_COUNTER_DECODE_FLAG_UNSYNCHRONIZED;
  memcpy(Bytes(32), &flags, sizeof(flags));
  End();
  uint64_t values[3] = {};
  bool contended = false;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS,
                        iree_hal_amd_gpu_pm4_capture_program_decode(
                            program_, record_.data(), values, &contended));
}

TEST_F(CaptureTest, IncompleteOrForeignResultIsDataLoss) {
  uint64_t values[3] = {};
  bool contended = false;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS,
                        iree_hal_amd_gpu_pm4_capture_program_decode(
                            program_, record_.data(), values, &contended));
  Begin();
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS,
                        iree_hal_amd_gpu_pm4_capture_program_decode(
                            program_, record_.data(), values, &contended));
  End();
  // The same storage does not decode as another selection's result.
  layout_.counters[0].id = AMDF_GPU_COUNTER_ID_SQG_ITEMS;
  iree_hal_amd_gpu_pm4_capture_program_t* other = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_capture_program_create(
      &api_, &layout_, kOwnershipAddress, iree_allocator_system(), &other));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS,
                        iree_hal_amd_gpu_pm4_capture_program_decode(
                            other, record_.data(), values, &contended));
  iree_hal_amd_gpu_pm4_capture_program_free(other);
}

TEST_F(CaptureTest, RejectsSequencesBeyondOneNop) {
  layout_.sequences[AMDF_GPU_COUNTER_SEQUENCE_SAMPLE_END].word_count = 0x4000;
  iree_hal_amd_gpu_pm4_capture_program_t* other = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      iree_hal_amd_gpu_pm4_capture_program_create(
          &api_, &layout_, kOwnershipAddress, iree_allocator_system(), &other));
  EXPECT_EQ(other, nullptr);
}

}  // namespace
