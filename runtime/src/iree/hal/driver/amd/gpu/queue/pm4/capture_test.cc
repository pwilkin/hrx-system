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

// Values are 64-bit words; the state record's first word is the flag.
amdf_status_t AMDF_CALL Decode(const amdf_gpu_counter_layout_t* layout,
                               const void* state, const void* sample,
                               uint32_t value_capacity, uint64_t* out_values,
                               amdf_gpu_counter_decode_flags_t* out_flags) {
  EXPECT_GE(value_capacity, layout->value_count);
  memcpy(out_values, sample, layout->value_count * sizeof(*out_values));
  memcpy(out_flags, state, sizeof(*out_flags));
  return AMDF_STATUS_OK;
}

// Two engines behind one page of records. The second address-dependent DWORD
// shares its word with a field above the page number.
constexpr amdf_gpu_trace_relocation_t kTraceRelocations[] = {
    {1, 12, 0, 0, 4096},
    {2, 44, 0x20000, 0, 4096},
    {4, 0, 0, 0, 16},
    {5, 32, 0, 0, 16},
};

amdf_status_t AMDF_CALL EncodeTrace(const amdf_gpu_trace_layout_t* layout,
                                    amdf_gpu_trace_sequence_t sequence,
                                    uint64_t address, uint32_t word_capacity,
                                    uint32_t* out_words) {
  EXPECT_EQ(address, 0u);
  EXPECT_EQ(word_capacity, layout->sequences[sequence].word_count);
  for (uint32_t i = 0; i < word_capacity; ++i) {
    out_words[i] = Marker(sequence, i);
  }
  return AMDF_STATUS_OK;
}

amdf_status_t AMDF_CALL QueryTraceRelocations(
    const amdf_gpu_trace_layout_t* layout, amdf_gpu_trace_sequence_t sequence,
    uint32_t capacity, amdf_gpu_trace_relocation_t* out_relocations) {
  EXPECT_EQ(capacity, layout->sequences[sequence].relocation_count);
  std::copy_n(kTraceRelocations, capacity, out_relocations);
  return AMDF_STATUS_OK;
}

// Reports the address and the record words it received.
amdf_status_t AMDF_CALL DecodeTrace(const amdf_gpu_trace_layout_t* layout,
                                    uint64_t address, const void* storage,
                                    uint32_t result_capacity,
                                    amdf_gpu_trace_result_t* out_results) {
  EXPECT_EQ(result_capacity, layout->engine_count);
  for (uint32_t i = 0; i < layout->engine_count; ++i) {
    out_results[i] = {};
    out_results[i].byte_length = address;
    memcpy(&out_results[i].flags, (const uint8_t*)storage + 16 * i, 4);
  }
  return AMDF_STATUS_OK;
}

// Executes the memory effects of the packets this layer adds. Native marker
// words are not packets, so callers pass the ranges around them.
class Memory {
 public:
  Memory(uint64_t (*ownership)[16], uint64_t record_address,
         std::vector<uint64_t>* record)
      : ownership_(ownership),
        record_address_(record_address),
        record_(record) {}

  void Execute(const uint32_t* words, const uint32_t* end) {
    while (words < end) {
      const uint32_t opcode = (words[0] >> 8) & 0xff;
      const uint32_t count = ((words[0] >> 16) & 0x3fff) + 2;
      if (opcode == 0x40) {
        *Word(words + 4) = *Word(words + 2);
      } else if (opcode == 0x37) {
        memcpy(Word(words + 2), words + 4, (count - 4) * 4);
      } else {
        // A compute flush has no memory effect.
        EXPECT_EQ(opcode, 0x46u);
      }
      words += count;
    }
    EXPECT_EQ(words, end);
  }

 private:
  uint64_t* Word(const uint32_t* pair) {
    const uint64_t address = pair[0] | ((uint64_t)pair[1] << 32);
    if (address >= kOwnershipAddress &&
        address < kOwnershipAddress + sizeof(*ownership_)) {
      return *ownership_ + (address - kOwnershipAddress) / 8;
    }
    EXPECT_GE(address, record_address_);
    EXPECT_LT(address, record_address_ + record_->size() * 8);
    return record_->data() + (address - record_address_) / 8;
  }

  uint64_t (*ownership_)[16];
  uint64_t record_address_;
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
    layout_.sequences[AMDF_GPU_COUNTER_SEQUENCE_OPEN] = {9, 2};
    layout_.sequences[AMDF_GPU_COUNTER_SEQUENCE_START] = {4, 0};
    layout_.sequences[AMDF_GPU_COUNTER_SEQUENCE_SAMPLE] = {12, 3};
    layout_.sequences[AMDF_GPU_COUNTER_SEQUENCE_CLOSE] = {5, 0};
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
    Memory(&ownership_, kResultAddress, &record_)
        .Execute(words.data(), words.data() + words.size() - 13);
  }

  void End() {
    const std::vector<uint32_t> words = Emit(program_->end);
    Memory(&ownership_, kResultAddress, &record_)
        .Execute(words.data() + 19, words.data() + words.size());
  }

  uint8_t* Bytes(uint32_t offset) { return (uint8_t*)record_.data() + offset; }

  // Checks one native sequence and the addresses it writes to.
  static void ExpectNative(const uint32_t* words,
                           amdf_gpu_counter_sequence_t sequence,
                           uint32_t word_count, uint32_t pair_count,
                           uint64_t address) {
    EXPECT_EQ(words[0], Marker(sequence, 0));
    EXPECT_EQ(words[word_count - 1], Marker(sequence, word_count - 1));
    for (uint32_t i = 0; i < pair_count; ++i) {
      EXPECT_EQ(words[1 + 3 * i], (uint32_t)(address + 8 * i));
      EXPECT_EQ(words[2 + 3 * i], (uint32_t)((address + 8 * i) >> 32));
    }
  }

  // Native table with recognizable sequences.
  amdf_gpu_profiling_api_t api_ = {};
  // Plan with odd sizes to expose offset mistakes.
  amdf_gpu_counter_layout_t layout_ = {};
  // Real program under test.
  iree_hal_amd_gpu_pm4_capture_program_t* program_ = nullptr;
  // Device ownership range shared by all intervals. Counters use word 0 and
  // traces word 8.
  uint64_t ownership_[16] = {};
  // Host view of one result record.
  std::vector<uint64_t> record_;
};

TEST_F(CaptureTest, NativeSequencesFollowTheRecordAddress) {
  // Header 32, state 12 rounded to 16, then a sample of 24 rounded to 32.
  EXPECT_EQ(program_->head_length, 48u);
  EXPECT_EQ(program_->result_length, 80u);
  const std::vector<uint32_t> begin = Emit(program_->begin);
  const std::vector<uint32_t> end = Emit(program_->end);
  ExpectNative(begin.data() + begin.size() - 13, AMDF_GPU_COUNTER_SEQUENCE_OPEN,
               9, 2, kResultAddress + 32);
  ExpectNative(begin.data() + begin.size() - 4, AMDF_GPU_COUNTER_SEQUENCE_START,
               4, 0, 0);
  // The interval waits for its work before the sample.
  EXPECT_EQ((end[0] >> 8) & 0xff, 0x46u);
  ExpectNative(end.data() + 2, AMDF_GPU_COUNTER_SEQUENCE_SAMPLE, 12, 3,
               kResultAddress + 48);
  ExpectNative(end.data() + 14, AMDF_GPU_COUNTER_SEQUENCE_CLOSE, 5, 0, 0);
}

// The parts of a series are those of one interval, except that a sample goes to
// an address of its own and does not wait.
TEST_F(CaptureTest, SeriesSplitsTheInterval) {
  std::vector<uint32_t> begin = Emit(program_->series.open);
  const std::vector<uint32_t> start = Emit(program_->series.start);
  begin.insert(begin.end(), start.begin(), start.end());
  EXPECT_EQ(begin, Emit(program_->begin));
  EXPECT_EQ(program_->series.start.fixup_count, 0u);

  const std::vector<uint32_t> sample = Emit(program_->series.sample);
  ASSERT_EQ(sample.size(), 12u);
  ExpectNative(sample.data(), AMDF_GPU_COUNTER_SEQUENCE_SAMPLE, 12, 3,
               kResultAddress);

  const std::vector<uint32_t> close = Emit(program_->series.close);
  const std::vector<uint32_t> end = Emit(program_->end);
  EXPECT_EQ(close, std::vector<uint32_t>(end.begin() + 14, end.end()));
}

TEST_F(CaptureTest, SkipHeaderCoversEveryWord) {
  for (const auto* sequence :
       {&program_->begin, &program_->end, &program_->series.open,
        &program_->series.start, &program_->series.sample,
        &program_->series.close}) {
    EXPECT_EQ(sequence->skip_header >> 30, 3u);
    EXPECT_EQ((sequence->skip_header >> 8) & 0xff, 0x10u);
    EXPECT_EQ(((sequence->skip_header >> 16) & 0x3fff) + 2,
              sequence->word_count);
    // The first word selects between both headers and is never relocated.
    if (sequence->fixup_count) {
      EXPECT_GT(sequence->fixups[0].word_offset, 0u);
      EXPECT_LT(sequence->fixups[sequence->fixup_count - 1].word_offset,
                sequence->word_count);
    }
    EXPECT_TRUE(std::is_sorted(sequence->fixups,
                               sequence->fixups + sequence->fixup_count,
                               [](const auto& a, const auto& b) {
                                 return a.word_offset < b.word_offset;
                               }));
  }
}

TEST_F(CaptureTest, ExclusiveIntervalDecodes) {
  Begin();
  EXPECT_EQ(ownership_[0], kResultAddress);
  const uint64_t sample[] = {10, 20, 30};
  memcpy(Bytes(48), sample, sizeof(sample));
  End();
  EXPECT_EQ(ownership_[0], 0u);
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
  ownership_[0] = UINT64_C(0x9000);
  Begin();
  End();
  bool contended = false;
  IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_capture_program_decode(
      program_, record_.data(), values, &contended));
  EXPECT_TRUE(contended);
  // Another interval began, and possibly ended, inside this one.
  for (uint64_t owner : {UINT64_C(0x9000), UINT64_C(0)}) {
    ownership_[0] = 0;
    Begin();
    ownership_[0] = owner;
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
  layout_.sequences[AMDF_GPU_COUNTER_SEQUENCE_SAMPLE].word_count = 0x4000;
  iree_hal_amd_gpu_pm4_capture_program_t* other = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      iree_hal_amd_gpu_pm4_capture_program_create(
          &api_, &layout_, kOwnershipAddress, iree_allocator_system(), &other));
  EXPECT_EQ(other, nullptr);
}

class TraceCaptureTest : public ::testing::Test {
 protected:
  // The storage ends where the high page bits change.
  static constexpr uint64_t kTraceAddress = (UINT64_C(3) << 44) - 4096;
  static constexpr uint32_t kStorageLength = 3 * 4096;

  void SetUp() override {
    api_.trace_layout_encode = EncodeTrace;
    api_.trace_layout_query_relocations = QueryTraceRelocations;
    api_.trace_layout_decode = DecodeTrace;
    layout_.storage_byte_length = kStorageLength;
    layout_.engine_byte_length = 4096;
    layout_.address_alignment = 4096;
    layout_.engine_count = 2;
    layout_.engines[1] = {1, 2, 8192};
    layout_.sequences[AMDF_GPU_TRACE_SEQUENCE_START] = {8, 4};
    layout_.sequences[AMDF_GPU_TRACE_SEQUENCE_STOP] = {7, 2};
    IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_capture_program_create_trace(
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
    iree_hal_amd_gpu_pm4_capture_sequence_emit(&sequence, kTraceAddress,
                                               words.data());
    return words;
  }

  void Begin() {
    const std::vector<uint32_t> words = Emit(program_->begin);
    Memory(&ownership_, kTraceAddress, &record_)
        .Execute(words.data(), words.data() + words.size() - 8);
  }

  void End() {
    const std::vector<uint32_t> words = Emit(program_->end);
    Memory(&ownership_, kTraceAddress, &record_)
        .Execute(words.data() + 7, words.data() + words.size());
  }

  // Native table with recognizable sequences.
  amdf_gpu_profiling_api_t api_ = {};
  // Plan of two engines.
  amdf_gpu_trace_layout_t layout_ = {};
  // Real program under test.
  iree_hal_amd_gpu_pm4_capture_program_t* program_ = nullptr;
  // Device ownership range shared by all intervals.
  uint64_t ownership_[16] = {};
  // Host view of one result record.
  std::vector<uint64_t> record_;
};

TEST_F(TraceCaptureTest, StorageComesFirstAndKeepsItsAlignment) {
  EXPECT_EQ(program_->result_alignment, 4096u);
  EXPECT_EQ(program_->header_offset, kStorageLength);
  EXPECT_EQ(program_->result_length, kStorageLength + 32);
}

TEST_F(TraceCaptureTest, SharedRegisterWordsKeepTheirOtherFields) {
  const std::vector<uint32_t> words = Emit(program_->begin);
  const uint32_t* start = words.data() + words.size() - 8;
  const uint64_t buffer = kTraceAddress + 4096;
  EXPECT_EQ(start[0], Marker(AMDF_GPU_TRACE_SEQUENCE_START, 0));
  EXPECT_EQ(start[1], (uint32_t)(buffer >> 12));
  EXPECT_EQ(start[2], 0x20003u);
  EXPECT_EQ(start[3], Marker(AMDF_GPU_TRACE_SEQUENCE_START, 3));
  EXPECT_EQ(start[4], (uint32_t)(kTraceAddress + 16));
  EXPECT_EQ(start[5], (uint32_t)((kTraceAddress + 16) >> 32));
}

TEST_F(TraceCaptureTest, IntervalsUseTheirOwnOwnershipWord) {
  // An open counter interval is no contention for a trace.
  ownership_[0] = UINT64_C(0x9000);
  Begin();
  EXPECT_EQ(ownership_[8], kTraceAddress);
  End();
  EXPECT_EQ(ownership_[8], 0u);
  EXPECT_EQ(ownership_[0], UINT64_C(0x9000));
  amdf_gpu_trace_result_t results[2] = {};
  bool contended = true;
  IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_capture_program_decode_trace(
      program_, record_.data(), results, &contended));
  EXPECT_FALSE(contended);
  // The native decoder receives the address the hardware used.
  EXPECT_EQ(results[1].byte_length, kTraceAddress);

  Begin();
  ownership_[8] = UINT64_C(0x9000);
  End();
  IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_capture_program_decode_trace(
      program_, record_.data(), results, &contended));
  EXPECT_TRUE(contended);
}

TEST_F(TraceCaptureTest, ForeignCollectorOnOneEngineIsContended) {
  Begin();
  End();
  const uint32_t flags = AMDF_GPU_TRACE_RESULT_FLAG_FOREIGN_STATE;
  memcpy((uint8_t*)record_.data() + 16, &flags, sizeof(flags));
  amdf_gpu_trace_result_t results[2] = {};
  bool contended = false;
  IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_capture_program_decode_trace(
      program_, record_.data(), results, &contended));
  EXPECT_TRUE(contended);
}

TEST_F(TraceCaptureTest, ResetForgetsTheRecord) {
  Begin();
  End();
  iree_hal_amd_gpu_pm4_capture_result_reset(program_, record_.data());
  amdf_gpu_trace_result_t results[2] = {};
  bool contended = false;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS,
                        iree_hal_amd_gpu_pm4_capture_program_decode_trace(
                            program_, record_.data(), results, &contended));
}

TEST_F(TraceCaptureTest, RejectsRecordsBeyond32BitOffsets) {
  layout_.storage_byte_length = UINT64_C(1) << 32;
  iree_hal_amd_gpu_pm4_capture_program_t* other = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      iree_hal_amd_gpu_pm4_capture_program_create_trace(
          &api_, &layout_, kOwnershipAddress, iree_allocator_system(), &other));
  EXPECT_EQ(other, nullptr);
}

}  // namespace
