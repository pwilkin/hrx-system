// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Tests for counter and trace capture intervals in command buffers.
//
// Counters differ between devices. These tests predict workitem and subgroup
// counts only: exactly for verified counters attributed to the interval, and as
// a lower bound for counters that include the whole device. All other counters
// are captured and decoded without a prediction.
//
// Traces are checked for their extent and flags. Their bytes are native.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#include "iree/hal/cts/util/test_base.h"

namespace iree::hal::cts {

class CommandBufferCaptureTest : public CtsTestBase<> {
 protected:
  static constexpr uint8_t kGuard = 0xA5;

  void SetUp() override {
    CtsTestBase::SetUp();
    if (HasFatalFailure() || IsSkipped()) {
      return;
    }
    iree_hal_queue_t* queue =
        QueueForCommandCategories(IREE_HAL_COMMAND_CATEGORY_DISPATCH);
    if (!queue) {
      GTEST_SKIP() << "device has no dispatch-capable queue";
    }
    family_ = iree_hal_queue_family(queue);
    if (!iree_any_bit_set(iree_hal_queue_family_spec(family_)->flags,
                          IREE_HAL_QUEUE_FAMILY_SPEC_FLAG_COMMAND_CAPTURES)) {
      iree_host_size_t count = 0;
      IREE_EXPECT_STATUS_IS(
          IREE_STATUS_UNIMPLEMENTED,
          iree_hal_capture_query_counters(family_, 0, nullptr, &count));
      GTEST_SKIP() << "queue family does not support captures";
    }
    QueryCounters();
    if (HasFatalFailure()) {
      return;
    }
    // Kernel with one workitem per workgroup that stores its workgroup ID.
    LoadExecutableOrSkipUnsupported(
        "command_buffer_dispatch_multi_workgroup_test.bin", &executable_);
    if (HasFatalFailure() || IsSkipped()) {
      return;
    }
    SelectCounters();
    if (HasFatalFailure() || IsSkipped()) {
      return;
    }
    CreateResultPool();
  }

  void TearDown() override {
    iree_hal_capture_set_release(set_);
    set_ = nullptr;
    iree_hal_executable_release(executable_);
    executable_ = nullptr;
    iree_hal_pool_release(result_pool_);
    result_pool_ = nullptr;
    CtsTestBase::TearDown();
  }

  void QueryCounters() {
    iree_host_size_t count = 0;
    iree_status_t status =
        iree_hal_capture_query_counters(family_, 0, nullptr, &count);
    if (count) {
      IREE_ASSERT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE, status);
    } else {
      IREE_ASSERT_OK(status);
    }
    ASSERT_GT(count, 0u) << "an advertised capability needs a counter";
    counters_.resize(count);
    IREE_ASSERT_OK(iree_hal_capture_query_counters(family_, counters_.size(),
                                                   counters_.data(), &count));
    ASSERT_EQ(count, counters_.size());
  }

  iree_status_t CreateSet(
      const std::vector<iree_hal_capture_counter_id_t>& counter_ids,
      iree_hal_capture_set_flags_t flags,
      iree_hal_capture_set_t** out_capture_set) const {
    const iree_hal_capture_set_params_t params = {
        .flags = flags,
        .counter_count = counter_ids.size(),
        .counter_ids = counter_ids.data(),
    };
    return iree_hal_capture_set_create(family_, &params, out_capture_set);
  }

  // Selects every portable counter that the hardware counts together, or the
  // first counter when none has a portable metric.
  void SelectCounters() {
    for (int portable = 1; portable >= 0 && !set_; --portable) {
      for (const auto& counter : counters_) {
        if (portable == (counter.metric == IREE_HAL_CAPTURE_METRIC_NATIVE)) {
          continue;
        }
        std::vector<iree_hal_capture_counter_id_t> ids = counter_ids_;
        ids.push_back(counter.id);
        iree_hal_capture_set_t* set = nullptr;
        // Only one set exists at a time: the current one may hold an exclusive
        // prerequisite.
        iree_hal_capture_set_release(set_);
        set_ = nullptr;
        iree_status_t status =
            CreateSet(ids, IREE_HAL_CAPTURE_SET_FLAG_NONE, &set);
        if (iree_status_is_permission_denied(status) ||
            iree_status_is_unavailable(status)) {
          const std::string message =
              FormatSkipStatus(iree::Status(std::move(status)));
          GTEST_SKIP() << "counters are not accessible: " << message;
        }
        if (iree_status_is_ok(status)) {
          counter_ids_ = std::move(ids);
          set_ = set;
        } else {
          IREE_ASSERT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, status);
          IREE_ASSERT_OK(
              CreateSet(counter_ids_, IREE_HAL_CAPTURE_SET_FLAG_NONE, &set_));
        }
        if (!portable) {
          return;
        }
      }
    }
    ASSERT_NE(set_, nullptr);
  }

  // Replaces the counter set with a small execution trace.
  void SelectTrace() {
    iree_hal_capture_set_release(set_);
    set_ = nullptr;
    const iree_hal_capture_set_params_t params = {
        .kind = IREE_HAL_CAPTURE_KIND_EXECUTION_TRACE,
        .trace = {.partition_length = 256 * 1024},
    };
    iree_status_t status = iree_hal_capture_set_create(family_, &params, &set_);
    if (iree_status_is_unimplemented(status) ||
        iree_status_is_permission_denied(status) ||
        iree_status_is_unavailable(status)) {
      const std::string message =
          FormatSkipStatus(iree::Status(std::move(status)));
      GTEST_SKIP() << "traces are not available: " << message;
    }
    IREE_ASSERT_OK(status);
    if (!Info().trace.is_verified) {
      GTEST_SKIP() << "trace programming never ran on this device";
    }
  }

  // Checks the trace in result |index| and returns its longest stream.
  uint64_t LongestStream(iree_hal_buffer_t* buffer, iree_host_size_t index) {
    const std::vector<uint8_t> bytes = ReadResult(buffer, index);
    for (size_t i = Info().result_length; i < bytes.size(); ++i) {
      if (bytes[i] != kGuard) {
        ADD_FAILURE() << "write after the result at byte " << i;
        return 0;
      }
    }
    std::vector<uint64_t> aligned(iree_host_align(Info().result_length, 8) / 8);
    memcpy(aligned.data(), bytes.data(), Info().result_length);
    std::vector<iree_hal_capture_trace_partition_t> partitions(
        Info().trace.partition_count);
    iree_hal_capture_result_flags_t flags = 0;
    IREE_EXPECT_OK(iree_hal_capture_set_decode_trace(
        set_,
        iree_make_const_byte_span(aligned.data(),
                                  (iree_host_size_t)Info().result_length),
        partitions.size(), partitions.data(), &flags));
    EXPECT_EQ(flags, IREE_HAL_CAPTURE_RESULT_FLAG_NONE)
        << "another collector used the trace hardware";
    uint64_t longest = 0;
    iree_device_size_t end = 0;
    for (size_t i = 0; i < partitions.size(); ++i) {
      const iree_hal_capture_trace_partition_t& partition = partitions[i];
      SCOPED_TRACE(partition.ordinal);
      EXPECT_EQ(partition.flags, IREE_HAL_CAPTURE_TRACE_PARTITION_FLAG_NONE);
      EXPECT_EQ(partition.dropped_count, 0u);
      if (i) {
        EXPECT_GT(partition.ordinal, partitions[i - 1].ordinal);
      }
      EXPECT_GE(partition.offset, end);
      end = partition.offset + partition.length;
      EXPECT_LE(end, Info().result_length);
      longest = std::max<uint64_t>(longest, partition.length);
    }
    return longest;
  }

  const iree_hal_capture_set_info_t& Info() const {
    return *iree_hal_capture_set_info(set_);
  }

  // Distance between results that satisfies the set's alignment and leaves a
  // guard behind each result.
  iree_device_size_t Stride() const {
    return iree_device_align(Info().result_length + 64,
                             Info().result_alignment);
  }

  void CreateResultPool() {
    const iree_hal_pool_family_access_t access = {
        .family = family_,
        .usage = IREE_HAL_BUFFER_USAGE_TRANSFER,
    };
    const iree_hal_pool_scope_t scope = {
        .family_count = 1,
        .families = &access,
        .host = {.access = IREE_HAL_MEMORY_ACCESS_ALL,
                 .modes = IREE_HAL_MAPPING_MODE_SCOPED},
    };
    iree_hal_slab_pool_options_t options;
    iree_hal_slab_pool_options_initialize(&options);
    options.preferences.host = scope.host;
    options.trace_name = IREE_SV("cts.capture");
    IREE_ASSERT_OK(iree_hal_slab_pool_create(device_group_, scope, &options,
                                             iree_allocator_system(),
                                             &result_pool_));
  }

  // Allocates guarded storage for |count| results.
  void AllocateResults(iree_host_size_t count, iree_hal_buffer_t** out_buffer) {
    IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
        result_pool_,
        iree_hal_make_pool_reservation_request(count * Stride(),
                                               Info().result_alignment),
        iree_infinite_timeout(), out_buffer));
    IREE_ASSERT_OK(iree_hal_buffer_map_fill(*out_buffer, 0, count * Stride(),
                                            &kGuard, sizeof(kGuard)));
  }

  std::vector<uint8_t> ReadResult(iree_hal_buffer_t* buffer,
                                  iree_host_size_t index) const {
    std::vector<uint8_t> bytes(Stride());
    IREE_EXPECT_OK(iree_hal_buffer_map_read(buffer, index * Stride(),
                                            bytes.data(), bytes.size()));
    return bytes;
  }

  static bool IsUntouched(const std::vector<uint8_t>& bytes) {
    return bytes == std::vector<uint8_t>(bytes.size(), kGuard);
  }

  iree_status_t Decode(const std::vector<uint8_t>& bytes,
                       std::vector<iree_hal_capture_value_t>* out_values,
                       iree_hal_capture_result_flags_t* out_flags) const {
    std::vector<uint64_t> aligned(iree_host_align(Info().result_length, 8) / 8);
    memcpy(aligned.data(), bytes.data(), Info().result_length);
    out_values->resize(Info().value_count);
    return iree_hal_capture_set_decode(
        set_,
        iree_make_const_byte_span(aligned.data(),
                                  (iree_host_size_t)Info().result_length),
        out_values->size(), out_values->data(), out_flags);
  }

  // Decodes result |index| and compares every predictable counter with a run of
  // |workgroup_count| one-workitem workgroups.
  void ExpectResult(iree_hal_buffer_t* buffer, iree_host_size_t index,
                    uint32_t workgroup_count) {
    const std::vector<uint8_t> bytes = ReadResult(buffer, index);
    ASSERT_EQ(bytes.size(), Stride());
    for (size_t i = Info().result_length; i < bytes.size(); ++i) {
      ASSERT_EQ(bytes[i], kGuard) << "write after the result at byte " << i;
    }
    std::vector<iree_hal_capture_value_t> values;
    iree_hal_capture_result_flags_t flags = 0;
    IREE_ASSERT_OK(Decode(bytes, &values, &flags));
    if (flags & IREE_HAL_CAPTURE_RESULT_FLAG_CONTENDED) {
      GTEST_SKIP() << "another collector used the counters";
    }
    for (iree_host_size_t i = 0; i < Info().counter_count; ++i) {
      const iree_hal_capture_set_counter_t& selected = Info().counters[i];
      const iree_hal_capture_counter_info_t& counter = Counter(selected.id);
      if (counter.metric != IREE_HAL_CAPTURE_METRIC_WORKITEMS &&
          counter.metric != IREE_HAL_CAPTURE_METRIC_SUBGROUPS) {
        continue;
      }
      SCOPED_TRACE(std::string(counter.name.data, counter.name.size));
      uint64_t total = 0;
      for (uint32_t j = 0; j < selected.value_count; ++j) {
        const iree_hal_capture_value_t value =
            values[selected.value_offset + j];
        total += counter.value_type == IREE_HAL_CAPTURE_VALUE_TYPE_FLOAT64
                     ? (uint64_t)value.f64
                     : value.u64;
      }
      if (counter.attribution == IREE_HAL_CAPTURE_ATTRIBUTION_DEVICE) {
        // Other work on the device can only add events.
        EXPECT_GE(total, workgroup_count);
      } else if (iree_any_bit_set(counter.flags,
                                  IREE_HAL_CAPTURE_COUNTER_FLAG_VERIFIED)) {
        EXPECT_EQ(total, workgroup_count);
      }
    }
  }

  const iree_hal_capture_counter_info_t& Counter(
      iree_hal_capture_counter_id_t id) const {
    for (const auto& counter : counters_) {
      if (counter.id == id) {
        return counter;
      }
    }
    ADD_FAILURE() << "set reports a counter the family does not have";
    return counters_.front();
  }

  bool indirect() const { return recording_mode() == RecordingMode::kIndirect; }

  // Slot 0 holds dispatch output and slot 1 holds results.
  void Begin(iree_hal_command_buffer_mode_t mode,
             iree_hal_command_buffer_t** out_command_buffer) {
    IREE_ASSERT_OK(iree_hal_command_buffer_create(
        family_, mode, IREE_HAL_COMMAND_CATEGORY_DISPATCH, indirect() ? 2 : 0,
        out_command_buffer));
    IREE_ASSERT_OK(iree_hal_command_buffer_begin(*out_command_buffer));
  }

  iree_hal_buffer_ref_t ResultRef(iree_hal_buffer_t* results,
                                  iree_host_size_t index) const {
    return indirect() ? iree_hal_make_indirect_buffer_ref(1, index * Stride(),
                                                          Info().result_length)
                      : iree_hal_make_buffer_ref(results, index * Stride(),
                                                 Info().result_length);
  }

  // Writes IDs for |workgroup_count| workgroups from |first_word| of the output
  // buffer. No barrier follows: intervals order execution themselves, and the
  // dispatches write disjoint ranges.
  void Dispatch(iree_hal_command_buffer_t* command_buffer,
                iree_hal_buffer_t* output, uint32_t first_word,
                uint32_t workgroup_count) {
    const iree_device_size_t offset = first_word * sizeof(uint32_t);
    const iree_device_size_t length = workgroup_count * sizeof(uint32_t);
    const iree_hal_buffer_ref_t binding =
        indirect() ? iree_hal_make_indirect_buffer_ref(0, offset, length)
                   : iree_hal_make_buffer_ref(output, offset, length);
    IREE_ASSERT_OK(iree_hal_command_buffer_dispatch(
        command_buffer, executable_, iree_hal_executable_function_from_index(0),
        iree_hal_make_static_dispatch_config(workgroup_count, 1, 1),
        iree_const_byte_span_empty(), {1, &binding},
        IREE_HAL_DISPATCH_FLAG_NONE));
  }

  void End(iree_hal_command_buffer_t* command_buffer) {
    const iree_hal_barrier_t publish = {
        .source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
        .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
        .flags = IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
    };
    IREE_ASSERT_OK(iree_hal_command_buffer_barrier(command_buffer, &publish));
    IREE_ASSERT_OK(iree_hal_command_buffer_end(command_buffer));
  }

  void Execute(iree_hal_command_buffer_t* command_buffer,
               iree_hal_buffer_t* output, iree_hal_buffer_t* results) {
    const iree_hal_buffer_binding_t bindings[] = {
        {output, 0, IREE_HAL_WHOLE_BUFFER},
        {results, 0, results ? IREE_HAL_WHOLE_BUFFER : 0},
    };
    IREE_ASSERT_OK(SubmitCommandBufferAndWait(
        command_buffer,
        {indirect() ? 2u : 0u, indirect() ? bindings : nullptr}));
  }

  // Family whose command buffers capture, borrowed from the device.
  const iree_hal_queue_family_t* family_ = nullptr;
  // Every counter of the family.
  std::vector<iree_hal_capture_counter_info_t> counters_;
  // Selection of |set_|.
  std::vector<iree_hal_capture_counter_id_t> counter_ids_;
  // Set used by most cases.
  iree_hal_capture_set_t* set_ = nullptr;
  // Host-visible pool for results.
  iree_hal_pool_t* result_pool_ = nullptr;
  // One-workitem kernel that stores its workgroup ID.
  iree_hal_executable_t* executable_ = nullptr;
};

TEST_P(CommandBufferCaptureTest, CounterDescriptions) {
  for (size_t i = 0; i < counters_.size(); ++i) {
    const auto& counter = counters_[i];
    SCOPED_TRACE(std::string(counter.name.data, counter.name.size));
    EXPECT_FALSE(iree_string_view_is_empty(counter.name));
    EXPECT_GT(counter.value_count, 0u);
    if (counter.metric != IREE_HAL_CAPTURE_METRIC_NATIVE) {
      EXPECT_EQ(counter.unit, IREE_HAL_CAPTURE_UNIT_COUNT);
    }
    for (size_t j = 0; j < i; ++j) {
      EXPECT_NE(counter.id, counters_[j].id);
    }
  }
}

TEST_P(CommandBufferCaptureTest, SetLayout) {
  const iree_hal_capture_set_info_t& info = Info();
  EXPECT_EQ(iree_hal_capture_set_queue_family(set_), family_);
  EXPECT_GT(info.result_length, 0u);
  EXPECT_TRUE(iree_device_size_is_power_of_two(info.result_alignment));
  ASSERT_EQ(info.counter_count, counter_ids_.size());
  std::vector<bool> used(info.value_count);
  for (iree_host_size_t i = 0; i < info.counter_count; ++i) {
    const auto& counter = info.counters[i];
    EXPECT_EQ(counter.id, counter_ids_[i]);
    EXPECT_EQ(counter.value_count, Counter(counter.id).value_count);
    ASSERT_LE(counter.value_offset + counter.value_count, info.value_count);
    for (uint32_t j = 0; j < counter.value_count; ++j) {
      EXPECT_FALSE(used[counter.value_offset + j]);
      used[counter.value_offset + j] = true;
    }
  }
  EXPECT_EQ(used, std::vector<bool>(info.value_count, true));
}

TEST_P(CommandBufferCaptureTest, UnknownCounterIsNotFound) {
  iree_hal_capture_set_release(set_);
  set_ = nullptr;
  iree_hal_capture_counter_id_t unknown = UINT64_MAX;
  for (const auto& counter : counters_) {
    ASSERT_NE(counter.id, unknown);
  }
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      CreateSet({unknown}, IREE_HAL_CAPTURE_SET_FLAG_NONE, &set_));
  EXPECT_EQ(set_, nullptr);
}

TEST_P(CommandBufferCaptureTest, UnwrittenResultIsDataLoss) {
  const std::vector<uint8_t> cleared(Info().result_length, 0);
  std::vector<iree_hal_capture_value_t> values;
  iree_hal_capture_result_flags_t flags = 0;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS,
                        Decode(cleared, &values, &flags));
}

// Unordered work on either side of an interval must not be counted, and the
// interval must not change what the commands compute.
TEST_P(CommandBufferCaptureTest, CountsOnlyEnclosedWork) {
  Ref<iree_hal_buffer_t> output, results;
  IREE_ASSERT_OK(CreateZeroedDeviceBuffer(1024 * 4, output.out()));
  ASSERT_NO_FATAL_FAILURE(AllocateResults(3, results.out()));
  Ref<iree_hal_command_buffer_t> command_buffer;
  ASSERT_NO_FATAL_FAILURE(
      Begin(IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT, command_buffer.out()));
  ASSERT_NO_FATAL_FAILURE(Dispatch(command_buffer, output, 0, 256));
  IREE_ASSERT_OK(iree_hal_command_buffer_begin_capture(
      command_buffer, set_, ResultRef(results, 1), IREE_HAL_CAPTURE_FLAG_NONE));
  ASSERT_NO_FATAL_FAILURE(Dispatch(command_buffer, output, 256, 128));
  ASSERT_NO_FATAL_FAILURE(Dispatch(command_buffer, output, 384, 128));
  IREE_ASSERT_OK(iree_hal_command_buffer_end_capture(command_buffer));
  ASSERT_NO_FATAL_FAILURE(Dispatch(command_buffer, output, 512, 512));
  ASSERT_NO_FATAL_FAILURE(End(command_buffer));

  std::vector<uint32_t> expected(1024);
  std::iota(expected.begin(), expected.begin() + 256, 0u);
  std::iota(expected.begin() + 256, expected.begin() + 384, 0u);
  std::iota(expected.begin() + 384, expected.begin() + 512, 0u);
  std::iota(expected.begin() + 512, expected.end(), 0u);
  // Counters start over in every execution of a reusable command buffer.
  for (int i = 0; i < 3; ++i) {
    ASSERT_NO_FATAL_FAILURE(Execute(command_buffer, output, results));
    ASSERT_NO_FATAL_FAILURE(ExpectResult(results, 1, 256));
    EXPECT_TRUE(IsUntouched(ReadResult(results, 0)));
    EXPECT_TRUE(IsUntouched(ReadResult(results, 2)));
    EXPECT_EQ(ReadBufferData<uint32_t>(output), expected);
  }
}

TEST_P(CommandBufferCaptureTest, SeveralIntervals) {
  static constexpr uint32_t kCounts[] = {64, 0, 256, 1};
  Ref<iree_hal_buffer_t> output, results;
  IREE_ASSERT_OK(CreateZeroedDeviceBuffer(256 * 4, output.out()));
  ASSERT_NO_FATAL_FAILURE(
      AllocateResults(IREE_ARRAYSIZE(kCounts), results.out()));
  static constexpr iree_hal_command_buffer_mode_t kModes[] = {
      IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT |
          IREE_HAL_COMMAND_BUFFER_MODE_UNVALIDATED,
      IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT,
  };
  for (iree_hal_command_buffer_mode_t mode : kModes) {
    Ref<iree_hal_command_buffer_t> command_buffer;
    ASSERT_NO_FATAL_FAILURE(Begin(mode, command_buffer.out()));
    for (size_t i = 0; i < IREE_ARRAYSIZE(kCounts); ++i) {
      IREE_ASSERT_OK(iree_hal_command_buffer_begin_capture(
          command_buffer, set_, ResultRef(results, i),
          IREE_HAL_CAPTURE_FLAG_NONE));
      // The intervals write the same IDs to the same words.
      if (kCounts[i]) {
        ASSERT_NO_FATAL_FAILURE(
            Dispatch(command_buffer, output, 0, kCounts[i]));
      }
      IREE_ASSERT_OK(iree_hal_command_buffer_end_capture(command_buffer));
    }
    ASSERT_NO_FATAL_FAILURE(End(command_buffer));
    ASSERT_NO_FATAL_FAILURE(Execute(command_buffer, output, results));
    for (size_t i = 0; i < IREE_ARRAYSIZE(kCounts); ++i) {
      SCOPED_TRACE(i);
      ASSERT_NO_FATAL_FAILURE(ExpectResult(results, i, kCounts[i]));
    }
  }
}

// An invocation selects whether an optional interval runs. The enclosed work
// runs either way.
TEST_P(CommandBufferCaptureTest, OptionalTarget) {
  Ref<iree_hal_command_buffer_t> command_buffer;
  ASSERT_NO_FATAL_FAILURE(
      Begin(IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT, command_buffer.out()));
  Ref<iree_hal_buffer_t> results;
  ASSERT_NO_FATAL_FAILURE(AllocateResults(2, results.out()));
  if (!indirect()) {
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          iree_hal_command_buffer_begin_capture(
                              command_buffer, set_, ResultRef(results, 0),
                              IREE_HAL_CAPTURE_FLAG_OPTIONAL_TARGET));
    return;
  }
  for (uint32_t i = 0; i < 2; ++i) {
    IREE_ASSERT_OK(iree_hal_command_buffer_begin_capture(
        command_buffer, set_, ResultRef(results, i),
        IREE_HAL_CAPTURE_FLAG_OPTIONAL_TARGET));
    ASSERT_NO_FATAL_FAILURE(Dispatch(command_buffer, nullptr, i * 64, 32 << i));
    IREE_ASSERT_OK(iree_hal_command_buffer_end_capture(command_buffer));
  }
  ASSERT_NO_FATAL_FAILURE(End(command_buffer));

  std::vector<uint32_t> expected(128);
  std::iota(expected.begin(), expected.begin() + 32, 0u);
  std::iota(expected.begin() + 64, expected.end(), 0u);
  for (bool bound : {false, true, false}) {
    Ref<iree_hal_buffer_t> output;
    IREE_ASSERT_OK(CreateZeroedDeviceBuffer(128 * 4, output.out()));
    IREE_ASSERT_OK(iree_hal_buffer_map_fill(results, 0, 2 * Stride(), &kGuard,
                                            sizeof(kGuard)));
    ASSERT_NO_FATAL_FAILURE(
        Execute(command_buffer, output, bound ? results.get() : nullptr));
    EXPECT_EQ(ReadBufferData<uint32_t>(output), expected);
    for (uint32_t i = 0; i < 2; ++i) {
      if (bound) {
        ASSERT_NO_FATAL_FAILURE(ExpectResult(results, i, 32 << i));
      } else {
        EXPECT_TRUE(IsUntouched(ReadResult(results, i)));
      }
    }
  }
}

// Recording retains the set even when the mode leaves other resources to the
// caller.
TEST_P(CommandBufferCaptureTest, CommandBufferRetainsTheSet) {
  Ref<iree_hal_buffer_t> output, results;
  IREE_ASSERT_OK(CreateZeroedDeviceBuffer(64 * 4, output.out()));
  ASSERT_NO_FATAL_FAILURE(AllocateResults(1, results.out()));
  Ref<iree_hal_command_buffer_t> command_buffer;
  ASSERT_NO_FATAL_FAILURE(
      Begin(IREE_HAL_COMMAND_BUFFER_MODE_UNRETAINED, command_buffer.out()));
  IREE_ASSERT_OK(iree_hal_command_buffer_begin_capture(
      command_buffer, set_, ResultRef(results, 0), IREE_HAL_CAPTURE_FLAG_NONE));
  ASSERT_NO_FATAL_FAILURE(Dispatch(command_buffer, output, 0, 64));
  IREE_ASSERT_OK(iree_hal_command_buffer_end_capture(command_buffer));
  ASSERT_NO_FATAL_FAILURE(End(command_buffer));
  iree_hal_capture_set_release(set_);
  set_ = nullptr;
  ASSERT_NO_FATAL_FAILURE(Execute(command_buffer, output, results));
  std::vector<uint32_t> expected(64);
  std::iota(expected.begin(), expected.end(), 0u);
  EXPECT_EQ(ReadBufferData<uint32_t>(output), expected);
}

// Another process can hold the clocks, so refusal is acceptable; a granted
// request must be reported and must not disturb the counts.
TEST_P(CommandBufferCaptureTest, StableClocks) {
  iree_hal_capture_set_release(set_);
  set_ = nullptr;
  iree_status_t status =
      CreateSet(counter_ids_, IREE_HAL_CAPTURE_SET_FLAG_STABLE_CLOCKS, &set_);
  if (iree_status_is_unavailable(status) ||
      iree_status_is_unimplemented(status) ||
      iree_status_is_permission_denied(status)) {
    const std::string message =
        FormatSkipStatus(iree::Status(std::move(status)));
    GTEST_SKIP() << "stable clocks are not granted: " << message;
  }
  IREE_ASSERT_OK(status);
  EXPECT_EQ(Info().flags, IREE_HAL_CAPTURE_SET_FLAG_STABLE_CLOCKS);
  Ref<iree_hal_buffer_t> output, results;
  IREE_ASSERT_OK(CreateZeroedDeviceBuffer(512 * 4, output.out()));
  ASSERT_NO_FATAL_FAILURE(AllocateResults(1, results.out()));
  Ref<iree_hal_command_buffer_t> command_buffer;
  ASSERT_NO_FATAL_FAILURE(
      Begin(IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT, command_buffer.out()));
  IREE_ASSERT_OK(iree_hal_command_buffer_begin_capture(
      command_buffer, set_, ResultRef(results, 0), IREE_HAL_CAPTURE_FLAG_NONE));
  ASSERT_NO_FATAL_FAILURE(Dispatch(command_buffer, output, 0, 512));
  IREE_ASSERT_OK(iree_hal_command_buffer_end_capture(command_buffer));
  ASSERT_NO_FATAL_FAILURE(End(command_buffer));
  ASSERT_NO_FATAL_FAILURE(Execute(command_buffer, output, results));
  ASSERT_NO_FATAL_FAILURE(ExpectResult(results, 0, 512));
}

TEST_P(CommandBufferCaptureTest, UnknownTraceSelectionIsNotFound) {
  ASSERT_NO_FATAL_FAILURE(SelectTrace());
  if (IsSkipped()) {
    return;
  }
  EXPECT_FALSE(iree_string_view_is_empty(Info().trace.format));
  EXPECT_GT(Info().trace.partition_count, 0u);
  const iree_string_pair_t selection =
      iree_make_cstring_pair("no such selection", "0");
  const iree_hal_capture_set_params_t params = {
      .kind = IREE_HAL_CAPTURE_KIND_EXECUTION_TRACE,
      .trace = {.selections = {.count = 1, .pairs = &selection}},
  };
  iree_hal_capture_set_t* capture_set = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      iree_hal_capture_set_create(family_, &params, &capture_set));
  EXPECT_EQ(capture_set, nullptr);
}

// The stream follows the enclosed work: nothing, then enough subgroups to
// reach every compute unit.
TEST_P(CommandBufferCaptureTest, TracesTheEnclosedWork) {
  static constexpr uint32_t kCounts[] = {0, 4096};
  ASSERT_NO_FATAL_FAILURE(SelectTrace());
  if (IsSkipped()) {
    return;
  }
  Ref<iree_hal_buffer_t> output, results;
  IREE_ASSERT_OK(CreateZeroedDeviceBuffer(3 * 4096 * 4, output.out()));
  ASSERT_NO_FATAL_FAILURE(AllocateResults(2, results.out()));
  Ref<iree_hal_command_buffer_t> command_buffer;
  ASSERT_NO_FATAL_FAILURE(
      Begin(IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT, command_buffer.out()));
  const iree_hal_capture_flags_t flags =
      indirect() ? IREE_HAL_CAPTURE_FLAG_OPTIONAL_TARGET
                 : IREE_HAL_CAPTURE_FLAG_NONE;
  for (uint32_t i = 0; i < 2; ++i) {
    ASSERT_NO_FATAL_FAILURE(Dispatch(command_buffer, output, 4096, 4096));
    IREE_ASSERT_OK(iree_hal_command_buffer_begin_capture(
        command_buffer, set_, ResultRef(results, i), flags));
    if (kCounts[i]) {
      ASSERT_NO_FATAL_FAILURE(Dispatch(command_buffer, output, 0, kCounts[i]));
    }
    IREE_ASSERT_OK(iree_hal_command_buffer_end_capture(command_buffer));
    ASSERT_NO_FATAL_FAILURE(Dispatch(command_buffer, output, 8192, 4096));
  }
  ASSERT_NO_FATAL_FAILURE(End(command_buffer));

  std::vector<uint32_t> expected(3 * 4096);
  for (uint32_t i = 0; i < expected.size(); ++i) {
    expected[i] = i % 4096;
  }
  for (int i = 0; i < 2; ++i) {
    IREE_ASSERT_OK(iree_hal_buffer_map_fill(results, 0, 2 * Stride(), &kGuard,
                                            sizeof(kGuard)));
    ASSERT_NO_FATAL_FAILURE(Execute(command_buffer, output, results));
    EXPECT_EQ(ReadBufferData<uint32_t>(output), expected);
    const uint64_t idle = LongestStream(results, 0);
    const uint64_t busy = LongestStream(results, 1);
    EXPECT_GT(busy, idle + 1024);
  }
  if (indirect()) {
    IREE_ASSERT_OK(iree_hal_buffer_map_fill(results, 0, 2 * Stride(), &kGuard,
                                            sizeof(kGuard)));
    ASSERT_NO_FATAL_FAILURE(Execute(command_buffer, output, nullptr));
    EXPECT_TRUE(IsUntouched(ReadResult(results, 0)));
    EXPECT_TRUE(IsUntouched(ReadResult(results, 1)));
    EXPECT_EQ(ReadBufferData<uint32_t>(output), expected);
  }
}

CTS_REGISTER_EXECUTABLE_COMMAND_BUFFER_TEST_SUITE(CommandBufferCaptureTest);

}  // namespace iree::hal::cts
