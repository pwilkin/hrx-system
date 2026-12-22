// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Tests for profiling sessions that trace the execution of queue operations.
//
// Trace bytes are opaque here. The tests check which operations get a trace,
// what each trace is attributed to and how the session accounts for the rest.

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <optional>
#include <vector>

#include "iree/hal/cts/util/profile_test_util.h"
#include "iree/hal/cts/util/test_base.h"

namespace iree::hal::cts {

class TraceSamplingTest : public CtsTestBase<> {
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

  // Begins a session that traces up to |max_trace_count| operations, or skips
  // the test when the device traces none.
  void BeginSession(uint64_t max_trace_count = 0) {
    iree_hal_device_profiling_options_t options = {};
    options.data_families = IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS |
                            IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_TRACES;
    options.sink = TestProfileSinkAsBase(&sink_);
    options.executable_traces.max_trace_count = max_trace_count;
    profiling_.emplace(device_);
    iree_status_t status = profiling_->Begin(&options);
    if (IsProfilingUnsupported(iree_status_code(status))) {
      iree_status_free(status);
      EXPECT_EQ(0, sink_.begin_count) << "a rejected session reached the sink";
      GTEST_SKIP() << "device does not trace execution";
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

  // Records dispatches of the given sizes. All write equal values to equal
  // words, so none needs a barrier.
  void Record(const std::vector<uint32_t>& workgroup_counts,
              iree_hal_command_buffer_t** out_command_buffer) {
    IREE_ASSERT_OK(iree_hal_command_buffer_create(
        iree_hal_queue_family(queue_),
        IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT |
            IREE_HAL_COMMAND_BUFFER_MODE_RETAIN_DISPATCH_METADATA,
        IREE_HAL_COMMAND_CATEGORY_DISPATCH, indirect() ? 1 : 0,
        out_command_buffer));
    IREE_ASSERT_OK(iree_hal_command_buffer_begin(*out_command_buffer));
    for (const uint32_t count : workgroup_counts) {
      ASSERT_NO_FATAL_FAILURE(Dispatch(*out_command_buffer, count));
    }
    ASSERT_NO_FATAL_FAILURE(End(*out_command_buffer));
  }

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

  // Runs |command_buffer|, whose largest dispatch has |workgroup_count|
  // workgroups, and checks its output.
  void Execute(iree_hal_command_buffer_t* command_buffer,
               uint32_t workgroup_count) {
    const iree_hal_buffer_binding_t binding = {output_, 0,
                                               IREE_HAL_WHOLE_BUFFER};
    IREE_ASSERT_OK(SubmitCommandBufferAndWait(
        command_buffer,
        {indirect() ? 1u : 0u, indirect() ? &binding : nullptr}));
    ASSERT_NO_FATAL_FAILURE(ExpectOutput(workgroup_count));
  }

  void QueueDispatch(uint32_t workgroup_count) {
    SemaphoreList wait;
    SemaphoreList signal(device_, {0}, {1});
    const iree_hal_buffer_ref_t binding = iree_hal_make_buffer_ref(
        output_, 0, workgroup_count * sizeof(uint32_t));
    IREE_ASSERT_OK(iree_hal_queue_dispatch(
        queue_, wait, signal, executable_,
        iree_hal_executable_function_from_index(0),
        iree_hal_make_static_dispatch_config(workgroup_count, 1, 1),
        iree_const_byte_span_empty(), {1, &binding}, /*barriers=*/nullptr,
        IREE_HAL_DISPATCH_FLAG_NONE));
    IREE_ASSERT_OK(iree_hal_semaphore_list_wait(signal, iree_infinite_timeout(),
                                                IREE_ASYNC_WAIT_FLAG_NONE));
    ASSERT_NO_FATAL_FAILURE(ExpectOutput(workgroup_count));
  }

  void ExpectOutput(uint32_t workgroup_count) {
    std::vector<uint32_t> expected(kOutputWordCount);
    std::iota(expected.begin(), expected.begin() + workgroup_count, 0u);
    EXPECT_EQ(ReadBufferData<uint32_t>(output_), expected);
    IREE_ASSERT_OK(ZeroDeviceBuffer(output_));
  }

  // Returns the first partition of each trace after checking that the
  // partitions of a trace agree and that some of them have contents.
  std::vector<iree_hal_profile_executable_trace_record_t> Traces() {
    std::vector<iree_hal_profile_executable_trace_record_t> traces;
    uint64_t length = 0;
    for (const auto& partition : sink_.traces) {
      const auto& record = partition.record;
      EXPECT_FALSE(record.flags &
                   (IREE_HAL_PROFILE_EXECUTABLE_TRACE_FLAG_INCOMPLETE |
                    IREE_HAL_PROFILE_EXECUTABLE_TRACE_FLAG_CONTENDED));
      if (traces.empty() || traces.back().trace_id != record.trace_id) {
        EXPECT_TRUE(traces.empty() || length) << "a trace has no contents";
        length = 0;
        traces.push_back(record);
      }
      const auto& first = traces.back();
      EXPECT_EQ(first.format, record.format);
      EXPECT_EQ(first.submission_id, record.submission_id);
      EXPECT_EQ(first.dispatch_event_id, record.dispatch_event_id);
      EXPECT_EQ(first.command_buffer_id, record.command_buffer_id);
      length += partition.bytes.size();
    }
    EXPECT_TRUE(traces.empty() || length) << "a trace has no contents";
    return traces;
  }

  // Largest dispatch is one workgroup per output word.
  static constexpr uint32_t kOutputWordCount = 4096;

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

// A recording is traced as a whole, up to the session's limit. Recordings made
// before the session need no preparation.
TEST_P(TraceSamplingTest, ExecutionsAreTracedUpToTheLimit) {
  Ref<iree_hal_command_buffer_t> command_buffer;
  ASSERT_NO_FATAL_FAILURE(Record({kOutputWordCount, 64}, command_buffer.out()));
  ASSERT_NO_FATAL_FAILURE(BeginSession(/*max_trace_count=*/2));
  if (IsSkipped()) {
    return;
  }
  sink_.expected_dispatch_flags =
      IREE_HAL_PROFILE_DISPATCH_EVENT_FLAG_COMMAND_BUFFER;
  sink_.expected_dispatch_command_indices = {0, 1, 0, 1, 0, 1};
  for (int i = 0; i < 3; ++i) {
    ASSERT_NO_FATAL_FAILURE(Execute(command_buffer, kOutputWordCount));
    // A device with a single trace buffer needs it back for the next one.
    IREE_ASSERT_OK(iree_hal_device_profiling_flush(device_));
  }
  ASSERT_NO_FATAL_FAILURE(EndSession());
  ASSERT_EQ(6u, sink_.dispatch_events.size());
  const auto traces = Traces();
  ASSERT_EQ(2u, traces.size());
  for (size_t i = 0; i < traces.size(); ++i) {
    SCOPED_TRACE(i);
    const auto& event = sink_.dispatch_events[2 * i];
    EXPECT_FALSE(traces[i].flags &
                 IREE_HAL_PROFILE_EXECUTABLE_TRACE_FLAG_DISPATCH_EVENT);
    EXPECT_EQ(event.command_buffer_id, traces[i].command_buffer_id);
    EXPECT_EQ(event.submission_id, traces[i].submission_id);
    EXPECT_EQ(UINT32_MAX, traces[i].command_index);
  }
  const auto& collection = sink_.collections.back();
  EXPECT_EQ(IREE_HAL_PROFILE_COLLECTION_STATE_PARTIAL, collection.state);
  EXPECT_EQ(IREE_HAL_PROFILE_COLLECTION_REASON_LIMIT, collection.reasons);
  EXPECT_EQ(2u, collection.operation_limit);
  EXPECT_EQ(3u, collection.selected_count);
  EXPECT_EQ(2u, collection.delivered_count);
}

TEST_P(TraceSamplingTest, QueueDispatchIsTraced) {
  ASSERT_NO_FATAL_FAILURE(BeginSession());
  if (IsSkipped()) {
    return;
  }
  ASSERT_NO_FATAL_FAILURE(QueueDispatch(kOutputWordCount));
  ASSERT_NO_FATAL_FAILURE(EndSession());
  ASSERT_EQ(1u, sink_.dispatch_events.size());
  const auto traces = Traces();
  ASSERT_EQ(1u, traces.size());
  const auto& event = sink_.dispatch_events[0];
  EXPECT_TRUE(traces[0].flags &
              IREE_HAL_PROFILE_EXECUTABLE_TRACE_FLAG_DISPATCH_EVENT);
  EXPECT_EQ(event.event_id, traces[0].dispatch_event_id);
  EXPECT_EQ(event.submission_id, traces[0].submission_id);
  EXPECT_EQ(event.executable_id, traces[0].executable_id);
  EXPECT_EQ(event.function_ordinal, traces[0].function_ordinal);
  EXPECT_EQ(IREE_HAL_PROFILE_COLLECTION_STATE_COMPLETE,
            sink_.collections.back().state);
}

// The application's own trace keeps the hardware, and its result does not
// change because a session runs.
TEST_P(TraceSamplingTest, ApplicationTracesTakePrecedence) {
  ASSERT_NO_FATAL_FAILURE(BeginSession());
  if (IsSkipped()) {
    return;
  }
  const iree_hal_capture_set_params_t params = {
      .kind = IREE_HAL_CAPTURE_KIND_EXECUTION_TRACE,
  };
  iree_hal_capture_set_t* set = nullptr;
  IREE_ASSERT_OK(iree_hal_capture_set_create(iree_hal_queue_family(queue_),
                                             &params, &set));
  const iree_hal_capture_set_info_t* info = iree_hal_capture_set_info(set);
  const iree_host_size_t result_length = (iree_host_size_t)info->result_length;
  Ref<iree_hal_buffer_t> result;
  iree_status_t status = CreateZeroedDeviceBuffer(result_length, result.out());
  Ref<iree_hal_command_buffer_t> command_buffer;
  if (iree_status_is_ok(status)) {
    status = iree_hal_command_buffer_create(
        iree_hal_queue_family(queue_),
        IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT |
            IREE_HAL_COMMAND_BUFFER_MODE_RETAIN_DISPATCH_METADATA,
        IREE_HAL_COMMAND_CATEGORY_DISPATCH, indirect() ? 1 : 0,
        command_buffer.out());
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_command_buffer_begin(command_buffer);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_command_buffer_begin_capture(
        command_buffer, set, iree_hal_make_buffer_ref(result, 0, result_length),
        IREE_HAL_CAPTURE_FLAG_NONE);
  }
  if (iree_status_is_ok(status)) {
    Dispatch(command_buffer, kOutputWordCount);
    status = iree_hal_command_buffer_end_capture(command_buffer);
  }
  if (iree_status_is_ok(status)) {
    End(command_buffer);
    sink_.expected_dispatch_flags =
        IREE_HAL_PROFILE_DISPATCH_EVENT_FLAG_COMMAND_BUFFER;
    sink_.expected_dispatch_command_indices = {1};
    Execute(command_buffer, kOutputWordCount);
    const std::vector<uint64_t> bytes = ReadBufferData<uint64_t>(result);
    std::vector<iree_hal_capture_trace_partition_t> partitions(
        info->trace.partition_count);
    iree_hal_capture_result_flags_t flags = 0;
    status = iree_hal_capture_set_decode_trace(
        set, iree_make_const_byte_span(bytes.data(), result_length),
        partitions.size(), partitions.data(), &flags);
    EXPECT_FALSE(flags & IREE_HAL_CAPTURE_RESULT_FLAG_CONTENDED);
    EXPECT_TRUE(std::any_of(
        partitions.begin(), partitions.end(),
        [](const auto& partition) { return partition.length != 0; }));
  }
  iree_hal_capture_set_release(set);
  IREE_ASSERT_OK(status);
  ASSERT_NO_FATAL_FAILURE(EndSession());
  EXPECT_EQ(1u, sink_.dispatch_events.size());
  EXPECT_TRUE(sink_.traces.empty());
  const auto& collection = sink_.collections.back();
  EXPECT_EQ(IREE_HAL_PROFILE_COLLECTION_REASON_APPLICATION_CAPTURE,
            collection.reasons);
  EXPECT_EQ(1u, collection.selected_count);
  EXPECT_EQ(1u, collection.skipped_count);
}

CTS_REGISTER_EXECUTABLE_COMMAND_BUFFER_TEST_SUITE(TraceSamplingTest);

}  // namespace iree::hal::cts
