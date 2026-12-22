// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Tests for profiling sessions that sample counters around each dispatch.
//
// The session's default selection holds one counter for each common metric the
// queue family has. These tests predict workitem and subgroup counts and check
// that every selected dispatch is accounted for.

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

#include "iree/hal/cts/util/profile_test_util.h"
#include "iree/hal/cts/util/test_base.h"

namespace iree::hal::cts {

class CounterSamplingTest : public CtsTestBase<> {
 protected:
  void SetUp() override {
    CtsTestBase::SetUp();
    if (HasFatalFailure() || IsSkipped()) {
      return;
    }
    queue_ = QueueForCommandCategories(IREE_HAL_COMMAND_CATEGORY_DISPATCH);
    if (!queue_) {
      GTEST_SKIP() << "device has no dispatch-capable queue";
    }
    // Kernel with one workitem per workgroup that stores its workgroup ID.
    LoadExecutableOrSkipUnsupported(
        "command_buffer_dispatch_multi_workgroup_test.bin", &executable_);
    if (HasFatalFailure() || IsSkipped()) {
      return;
    }
    IREE_ASSERT_OK(CreateZeroedDeviceBuffer(kOutputWordCount * 4, &output_));
    TestProfileSinkInitialize(&sink_);
    sink_.validate_dispatch_workgroup_count = false;
  }

  void TearDown() override {
    profiling_.reset();
    iree_hal_buffer_release(output_);
    iree_hal_executable_release(executable_);
    CtsTestBase::TearDown();
  }

  // Begins a session with the default counters, or skips the test when the
  // device samples none.
  void BeginSession(uint64_t max_sample_count = 0,
                    iree_hal_profile_capture_filter_t filter = {}) {
    iree_hal_device_profiling_options_t options = {};
    options.capture_filter = filter;
    options.data_families = IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS |
                            IREE_HAL_DEVICE_PROFILING_DATA_COUNTER_SAMPLES;
    options.sink = TestProfileSinkAsBase(&sink_);
    options.counter_samples.max_sample_count = max_sample_count;
    profiling_.emplace(device_);
    iree_status_t status = profiling_->Begin(&options);
    if (IsProfilingUnsupported(iree_status_code(status))) {
      iree_status_free(status);
      EXPECT_EQ(0, sink_.begin_count) << "a rejected session reached the sink";
      GTEST_SKIP() << "device does not sample counters";
    }
    IREE_ASSERT_OK(status);
  }

  void EndSession() {
    IREE_ASSERT_OK(profiling_->End());
    EXPECT_EQ(1, sink_.end_count);
    EXPECT_FALSE(sink_.write_after_end);
    ASSERT_FALSE(sink_.collections.empty());
  }

  bool indirect() const { return recording_mode() == RecordingMode::kIndirect; }

  void Begin(iree_hal_command_buffer_mode_t mode,
             iree_hal_command_buffer_t** out_command_buffer) {
    IREE_ASSERT_OK(iree_hal_command_buffer_create(
        iree_hal_queue_family(queue_),
        mode | IREE_HAL_COMMAND_BUFFER_MODE_RETAIN_DISPATCH_METADATA,
        IREE_HAL_COMMAND_CATEGORY_DISPATCH, indirect() ? 1 : 0,
        out_command_buffer));
    IREE_ASSERT_OK(iree_hal_command_buffer_begin(*out_command_buffer));
  }

  // Writes the IDs of |workgroup_count| workgroups from the first output word.
  // Every dispatch writes equal values to equal words, so none needs a barrier.
  void Dispatch(iree_hal_command_buffer_t* command_buffer,
                uint32_t workgroup_count) {
    const iree_device_size_t length = workgroup_count * sizeof(uint32_t);
    const iree_hal_buffer_ref_t binding =
        indirect() ? iree_hal_make_indirect_buffer_ref(0, 0, length)
                   : iree_hal_make_buffer_ref(output_, 0, length);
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

  void Execute(iree_hal_command_buffer_t* command_buffer) {
    const iree_hal_buffer_binding_t binding = {output_, 0,
                                               IREE_HAL_WHOLE_BUFFER};
    IREE_ASSERT_OK(SubmitCommandBufferAndWait(
        command_buffer,
        {indirect() ? 1u : 0u, indirect() ? &binding : nullptr}));
  }

  // Checks the output of the largest dispatch and clears it.
  void ExpectOutput(uint32_t workgroup_count) {
    std::vector<uint32_t> expected(kOutputWordCount);
    std::iota(expected.begin(), expected.begin() + workgroup_count, 0u);
    EXPECT_EQ(ReadBufferData<uint32_t>(output_), expected);
    IREE_ASSERT_OK(ZeroDeviceBuffer(output_));
  }

  // True if the default selection counts |metric| exactly.
  bool IsPredictable(iree_hal_capture_metric_t metric) {
    const iree_hal_queue_family_t* family = iree_hal_queue_family(queue_);
    iree_host_size_t count = 0;
    iree_status_ignore(
        iree_hal_capture_query_counters(family, 0, nullptr, &count));
    std::vector<iree_hal_capture_counter_info_t> counters(count);
    IREE_EXPECT_OK(iree_hal_capture_query_counters(family, counters.size(),
                                                   counters.data(), &count));
    return std::any_of(
        counters.begin(), counters.end(), [&](const auto& counter) {
          return counter.metric == metric &&
                 counter.attribution == IREE_HAL_CAPTURE_ATTRIBUTION_INTERVAL &&
                 iree_any_bit_set(counter.flags,
                                  IREE_HAL_CAPTURE_COUNTER_FLAG_VERIFIED);
        });
  }

  // Checks that each sample counted the given number of one-workitem workgroups
  // and refers to its dispatch event.
  void ExpectSamples(const std::vector<uint32_t>& workgroup_counts) {
    ASSERT_EQ(sink_.counter_samples.size(), workgroup_counts.size());
    for (const iree_hal_capture_metric_t metric :
         {IREE_HAL_CAPTURE_METRIC_WORKITEMS,
          IREE_HAL_CAPTURE_METRIC_SUBGROUPS}) {
      if (!IsPredictable(metric)) {
        continue;
      }
      const iree_string_view_t name = iree_hal_capture_metric_name(metric);
      SCOPED_TRACE(std::string(name.data, name.size));
      const auto counter = std::find_if(
          sink_.counters.begin(), sink_.counters.end(),
          [&](const auto& candidate) {
            return candidate.name == std::string(name.data, name.size);
          });
      ASSERT_NE(counter, sink_.counters.end());
      for (size_t i = 0; i < workgroup_counts.size(); ++i) {
        SCOPED_TRACE(i);
        const auto& values = sink_.counter_samples[i].values;
        const auto begin = values.begin() + counter->record.sample_value_offset;
        EXPECT_EQ(
            std::accumulate(begin, begin + counter->record.sample_value_count,
                            uint64_t{0}),
            workgroup_counts[i]);
      }
    }
    for (size_t i = 0; i < workgroup_counts.size(); ++i) {
      SCOPED_TRACE(i);
      const auto& sample = sink_.counter_samples[i].record;
      EXPECT_EQ(IREE_HAL_PROFILE_COUNTER_SAMPLE_SCOPE_DISPATCH, sample.scope);
      ASSERT_TRUE(sample.flags &
                  IREE_HAL_PROFILE_COUNTER_SAMPLE_FLAG_DISPATCH_EVENT);
      const auto event =
          std::find_if(sink_.dispatch_events.begin(),
                       sink_.dispatch_events.end(), [&](const auto& candidate) {
                         return candidate.event_id == sample.dispatch_event_id;
                       });
      ASSERT_NE(event, sink_.dispatch_events.end());
      EXPECT_EQ(event->workgroup_count[0], workgroup_counts[i]);
      EXPECT_EQ(event->submission_id, sample.submission_id);
      EXPECT_EQ(event->executable_id, sample.executable_id);
      EXPECT_EQ(event->function_ordinal, sample.function_ordinal);
      EXPECT_EQ(event->command_index, sample.command_index);
    }
  }

  // Largest prediction is one workgroup per output word.
  static constexpr uint32_t kOutputWordCount = 256;

  // Queue running all dispatches, borrowed from the device.
  iree_hal_queue_t* queue_ = nullptr;
  // One-workitem kernel that stores its workgroup ID.
  iree_hal_executable_t* executable_ = nullptr;
  // Destination of every dispatch.
  iree_hal_buffer_t* output_ = nullptr;
  // Records of the session.
  TestProfileSink sink_ = {};
  // Session ended by the test or by teardown.
  std::optional<DeviceProfilingScope> profiling_;
};

TEST_P(CounterSamplingTest, EveryExecutionOfARecordingIsSampled) {
  ASSERT_NO_FATAL_FAILURE(BeginSession());
  if (IsSkipped()) {
    return;
  }
  Ref<iree_hal_command_buffer_t> command_buffer;
  ASSERT_NO_FATAL_FAILURE(
      Begin(IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT, command_buffer.out()));
  for (const uint32_t count : {64, 256, 1}) {
    ASSERT_NO_FATAL_FAILURE(Dispatch(command_buffer, count));
  }
  ASSERT_NO_FATAL_FAILURE(End(command_buffer));
  sink_.expected_dispatch_flags =
      IREE_HAL_PROFILE_DISPATCH_EVENT_FLAG_COMMAND_BUFFER;
  sink_.expected_dispatch_command_indices = {0, 1, 2, 0, 1, 2};
  for (int i = 0; i < 2; ++i) {
    ASSERT_NO_FATAL_FAILURE(Execute(command_buffer));
    ASSERT_NO_FATAL_FAILURE(ExpectOutput(256));
  }
  ASSERT_NO_FATAL_FAILURE(EndSession());
  ASSERT_NO_FATAL_FAILURE(ExpectSamples({64, 256, 1, 64, 256, 1}));
  const auto& collection = sink_.collections.back();
  EXPECT_EQ(IREE_HAL_PROFILE_COLLECTION_STATE_COMPLETE, collection.state);
  EXPECT_EQ(6u, collection.selected_count);
  EXPECT_EQ(6u, collection.delivered_count);
}

TEST_P(CounterSamplingTest, OneShotRecordingIsSampled) {
  ASSERT_NO_FATAL_FAILURE(BeginSession());
  if (IsSkipped()) {
    return;
  }
  Ref<iree_hal_command_buffer_t> command_buffer;
  ASSERT_NO_FATAL_FAILURE(
      Begin(IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT, command_buffer.out()));
  ASSERT_NO_FATAL_FAILURE(Dispatch(command_buffer, 128));
  ASSERT_NO_FATAL_FAILURE(End(command_buffer));
  sink_.expected_dispatch_flags =
      IREE_HAL_PROFILE_DISPATCH_EVENT_FLAG_COMMAND_BUFFER;
  sink_.expected_dispatch_command_indices = {0};
  ASSERT_NO_FATAL_FAILURE(Execute(command_buffer));
  ASSERT_NO_FATAL_FAILURE(ExpectOutput(128));
  ASSERT_NO_FATAL_FAILURE(EndSession());
  ASSERT_NO_FATAL_FAILURE(ExpectSamples({128}));
}

TEST_P(CounterSamplingTest, QueueDispatchesAreSampledUpToTheLimit) {
  ASSERT_NO_FATAL_FAILURE(BeginSession(/*max_sample_count=*/2));
  if (IsSkipped()) {
    return;
  }
  for (const uint32_t count : {32, 256, 100}) {
    SemaphoreList wait;
    SemaphoreList signal(device_, {0}, {1});
    const iree_hal_buffer_ref_t binding =
        iree_hal_make_buffer_ref(output_, 0, count * sizeof(uint32_t));
    IREE_ASSERT_OK(iree_hal_queue_dispatch(
        queue_, wait, signal, executable_,
        iree_hal_executable_function_from_index(0),
        iree_hal_make_static_dispatch_config(count, 1, 1),
        iree_const_byte_span_empty(), {1, &binding}, /*barriers=*/nullptr,
        IREE_HAL_DISPATCH_FLAG_NONE));
    IREE_ASSERT_OK(iree_hal_semaphore_list_wait(signal, iree_infinite_timeout(),
                                                IREE_ASYNC_WAIT_FLAG_NONE));
    ASSERT_NO_FATAL_FAILURE(ExpectOutput(count));
  }
  ASSERT_NO_FATAL_FAILURE(EndSession());
  EXPECT_EQ(3u, sink_.dispatch_events.size());
  ASSERT_NO_FATAL_FAILURE(ExpectSamples({32, 256}));
  const auto& collection = sink_.collections.back();
  EXPECT_EQ(IREE_HAL_PROFILE_COLLECTION_STATE_PARTIAL, collection.state);
  EXPECT_EQ(IREE_HAL_PROFILE_COLLECTION_REASON_LIMIT, collection.reasons);
  EXPECT_EQ(2u, collection.operation_limit);
  EXPECT_EQ(3u, collection.selected_count);
  EXPECT_EQ(2u, collection.delivered_count);
}

// The application's own interval keeps the counters, and its result does not
// change because a session runs.
TEST_P(CounterSamplingTest, ApplicationCapturesTakePrecedence) {
  ASSERT_NO_FATAL_FAILURE(BeginSession());
  if (IsSkipped()) {
    return;
  }
  const iree_hal_queue_family_t* family = iree_hal_queue_family(queue_);
  iree_host_size_t count = 0;
  iree_status_ignore(
      iree_hal_capture_query_counters(family, 0, nullptr, &count));
  std::vector<iree_hal_capture_counter_info_t> counters(count);
  IREE_ASSERT_OK(iree_hal_capture_query_counters(family, counters.size(),
                                                 counters.data(), &count));
  const auto counter =
      std::find_if(counters.begin(), counters.end(), [](const auto& candidate) {
        return candidate.metric == IREE_HAL_CAPTURE_METRIC_SUBGROUPS;
      });
  if (counter == counters.end()) {
    GTEST_SKIP() << "no counter to predict";
  }
  const iree_hal_capture_set_params_t params = {
      .counter_count = 1,
      .counter_ids = &counter->id,
  };
  iree_hal_capture_set_t* set = nullptr;
  IREE_ASSERT_OK(iree_hal_capture_set_create(family, &params, &set));
  const iree_host_size_t result_length =
      (iree_host_size_t)iree_hal_capture_set_info(set)->result_length;
  Ref<iree_hal_buffer_t> result;
  iree_status_t status = CreateZeroedDeviceBuffer(result_length, result.out());
  Ref<iree_hal_command_buffer_t> command_buffer;
  if (iree_status_is_ok(status)) {
    Begin(IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT, command_buffer.out());
    Dispatch(command_buffer, 64);
    status = iree_hal_command_buffer_begin_capture(
        command_buffer, set, iree_hal_make_buffer_ref(result, 0, result_length),
        IREE_HAL_CAPTURE_FLAG_NONE);
  }
  if (iree_status_is_ok(status)) {
    Dispatch(command_buffer, 256);
    status = iree_hal_command_buffer_end_capture(command_buffer);
  }
  if (iree_status_is_ok(status)) {
    Dispatch(command_buffer, 32);
    End(command_buffer);
    sink_.expected_dispatch_flags =
        IREE_HAL_PROFILE_DISPATCH_EVENT_FLAG_COMMAND_BUFFER;
    sink_.expected_dispatch_command_indices = {0, 2, 4};
    Execute(command_buffer);
    ExpectOutput(256);
    const std::vector<uint64_t> bytes = ReadBufferData<uint64_t>(result);
    std::vector<iree_hal_capture_value_t> values(
        iree_hal_capture_set_info(set)->value_count);
    iree_hal_capture_result_flags_t flags = 0;
    status = iree_hal_capture_set_decode(
        set, iree_make_const_byte_span(bytes.data(), result_length),
        values.size(), values.data(), &flags);
    EXPECT_FALSE(flags & IREE_HAL_CAPTURE_RESULT_FLAG_CONTENDED);
    if (iree_status_is_ok(status) &&
        IsPredictable(IREE_HAL_CAPTURE_METRIC_SUBGROUPS)) {
      uint64_t total = 0;
      for (const auto& value : values) {
        total += value.u64;
      }
      EXPECT_EQ(256u, total);
    }
  }
  iree_hal_capture_set_release(set);
  IREE_ASSERT_OK(status);
  ASSERT_NO_FATAL_FAILURE(EndSession());
  EXPECT_EQ(3u, sink_.dispatch_events.size());
  ASSERT_NO_FATAL_FAILURE(ExpectSamples({64, 32}));
  const auto& collection = sink_.collections.back();
  EXPECT_EQ(IREE_HAL_PROFILE_COLLECTION_REASON_APPLICATION_CAPTURE,
            collection.reasons);
  EXPECT_EQ(3u, collection.selected_count);
  EXPECT_EQ(1u, collection.skipped_count);
}

// Packets are chosen while recording. A session reports recordings it cannot
// sample, and its own recordings stay usable after it ended.
TEST_P(CounterSamplingTest, RecordingsCrossSessionBoundaries) {
  Ref<iree_hal_command_buffer_t> before, during;
  ASSERT_NO_FATAL_FAILURE(
      Begin(IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT, before.out()));
  ASSERT_NO_FATAL_FAILURE(Dispatch(before, 64));
  ASSERT_NO_FATAL_FAILURE(End(before));
  ASSERT_NO_FATAL_FAILURE(BeginSession());
  if (IsSkipped()) {
    return;
  }
  ASSERT_NO_FATAL_FAILURE(
      Begin(IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT, during.out()));
  ASSERT_NO_FATAL_FAILURE(Dispatch(during, 256));
  ASSERT_NO_FATAL_FAILURE(End(during));
  sink_.expected_dispatch_flags =
      IREE_HAL_PROFILE_DISPATCH_EVENT_FLAG_COMMAND_BUFFER;
  sink_.expected_dispatch_command_indices = {0, 0};
  ASSERT_NO_FATAL_FAILURE(Execute(before));
  ASSERT_NO_FATAL_FAILURE(ExpectOutput(64));
  ASSERT_NO_FATAL_FAILURE(Execute(during));
  ASSERT_NO_FATAL_FAILURE(ExpectOutput(256));
  ASSERT_NO_FATAL_FAILURE(EndSession());
  ASSERT_NO_FATAL_FAILURE(ExpectSamples({256}));
  const auto& collection = sink_.collections.back();
  EXPECT_EQ(IREE_HAL_PROFILE_COLLECTION_REASON_RECORDING, collection.reasons);
  EXPECT_EQ(2u, collection.selected_count);
  EXPECT_EQ(1u, collection.skipped_count);
  ASSERT_NO_FATAL_FAILURE(Execute(during));
  ASSERT_NO_FATAL_FAILURE(ExpectOutput(256));
}

// The filter names the same operation as the dispatch's own event, also behind
// a barrier that the implementation folds into the dispatch.
TEST_P(CounterSamplingTest, FilterSelectsTheCommandBehindABarrier) {
  iree_hal_profile_capture_filter_t filter = {};
  filter.flags = IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_COMMAND_INDEX;
  filter.command_index = 2;
  ASSERT_NO_FATAL_FAILURE(BeginSession(/*max_sample_count=*/0, filter));
  if (IsSkipped()) {
    return;
  }
  Ref<iree_hal_command_buffer_t> command_buffer;
  ASSERT_NO_FATAL_FAILURE(
      Begin(IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT, command_buffer.out()));
  const iree_hal_barrier_t barrier = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
  };
  ASSERT_NO_FATAL_FAILURE(Dispatch(command_buffer, 64));
  IREE_ASSERT_OK(iree_hal_command_buffer_barrier(command_buffer, &barrier));
  ASSERT_NO_FATAL_FAILURE(Dispatch(command_buffer, 256));
  IREE_ASSERT_OK(iree_hal_command_buffer_barrier(command_buffer, &barrier));
  ASSERT_NO_FATAL_FAILURE(Dispatch(command_buffer, 32));
  ASSERT_NO_FATAL_FAILURE(End(command_buffer));
  sink_.expected_dispatch_flags =
      IREE_HAL_PROFILE_DISPATCH_EVENT_FLAG_COMMAND_BUFFER;
  sink_.expected_dispatch_command_indices = {2};
  ASSERT_NO_FATAL_FAILURE(Execute(command_buffer));
  ASSERT_NO_FATAL_FAILURE(ExpectOutput(256));
  ASSERT_NO_FATAL_FAILURE(EndSession());
  ASSERT_NO_FATAL_FAILURE(ExpectSamples({256}));
  const auto& collection = sink_.collections.back();
  EXPECT_EQ(IREE_HAL_PROFILE_COLLECTION_STATE_COMPLETE, collection.state);
  EXPECT_EQ(1u, collection.selected_count);
}

CTS_REGISTER_EXECUTABLE_COMMAND_BUFFER_TEST_SUITE(CounterSamplingTest);

}  // namespace iree::hal::cts
