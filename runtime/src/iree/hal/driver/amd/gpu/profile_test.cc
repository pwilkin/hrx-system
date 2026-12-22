// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/profile.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "iree/hal/utils/counter_profile.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

struct ProfileAllocator {
  // Runs at the real host-allocation boundary, before forwarding or failing.
  std::function<void()> before_allocate;
  // Dependency failure leaves existing allocations and frees operational.
  bool fail = false;
  // Allocation requests, excluding frees, for allocation-free flush checks.
  uint32_t allocation_count = 0;

  iree_allocator_t allocator() {
    return {this, [](void* self, iree_allocator_command_t command,
                     const void* params, void** inout_pointer) {
              auto& allocator = *static_cast<ProfileAllocator*>(self);
              if (command != IREE_ALLOCATOR_COMMAND_FREE) {
                ++allocator.allocation_count;
                if (allocator.before_allocate) {
                  allocator.before_allocate();
                }
                if (allocator.fail) {
                  return iree_status_from_code(IREE_STATUS_RESOURCE_EXHAUSTED);
                }
              }
              const auto system = iree_allocator_system();
              return system.ctl(system.self, command, params, inout_pointer);
            }};
  }
};

struct ProfileSink {
  // Stack-owned sink resource, retained by each active session.
  iree_hal_resource_t resource;
  // Successful queue-event writes, copied before the callback returns.
  std::vector<iree_hal_profile_queue_event_t> events;
  // Successful device metadata records.
  std::vector<iree_hal_profile_device_record_t> devices;
  // Successful queue metadata records.
  std::vector<iree_hal_profile_queue_record_t> queues;
  // Completed device samples copied before the producer reuses its storage.
  std::vector<iree_hal_profile_dispatch_event_t> dispatches;
  // Host-only identities emitted before referring dispatch records.
  std::vector<uint64_t> executables;
  // Reflected function names, including names after the source is destroyed.
  std::vector<std::string> functions;
  // Host recording identities retained independently of native IBs.
  std::vector<uint64_t> commands;
  // Original code-object records and their payloads, copied at the sink.
  std::vector<iree_hal_profile_executable_code_object_record_t> code_objects;
  // Image bytes corresponding to code_objects in emission order.
  std::vector<std::vector<uint8_t>> images;
  // Counter samples with their values, in emission order.
  std::vector<std::pair<iree_hal_profile_counter_sample_record_t, uint64_t>>
      samples;
  // Dispatch events already written when each sample arrived.
  std::vector<size_t> sample_dispatch_counts;
  // Latest account of the session's counter samples.
  iree_hal_profile_collection_record_t collection = {};
  // Trace partitions with their bytes, in emission order.
  std::vector<std::pair<iree_hal_profile_executable_trace_record_t, uint64_t>>
      traces;
  // Every native placement sharing an emitted image.
  std::vector<iree_hal_profile_executable_code_object_load_record_t> loads;
  // Metadata loss with an unknown number of missing unique executables.
  size_t incomplete_metadata = 0;
  // Optional producer work during a sink write, exercising lock separation.
  std::function<void()> during_write;
  // Successfully reported drops across all queue streams.
  uint64_t dropped = 0;
  // Number of session starts.
  int begins = 0;
  // Number of terminal callbacks.
  int ends = 0;
  // Producer status supplied to the most recent terminal callback.
  iree_status_code_t end_status = IREE_STATUS_OK;
  // Dependency failure injected at the sink boundary.
  bool fail_write = false;
  // Optional content type at which a write fails after earlier chunks succeed.
  iree_string_view_t fail_content_type = {};

  iree_hal_profile_sink_t* base() {
    return reinterpret_cast<iree_hal_profile_sink_t*>(this);
  }

  static void Destroy(iree_hal_profile_sink_t*) {}
  static iree_status_t Begin(iree_hal_profile_sink_t* base,
                             const iree_hal_profile_chunk_metadata_t*) {
    ++reinterpret_cast<ProfileSink*>(base)->begins;
    return iree_ok_status();
  }
  static iree_status_t End(iree_hal_profile_sink_t* base,
                           const iree_hal_profile_chunk_metadata_t*,
                           iree_status_code_t code) {
    auto& sink = *reinterpret_cast<ProfileSink*>(base);
    ++sink.ends;
    sink.end_status = code;
    return iree_ok_status();
  }
  static iree_status_t Write(iree_hal_profile_sink_t* base,
                             const iree_hal_profile_chunk_metadata_t* metadata,
                             iree_host_size_t count,
                             const iree_const_byte_span_t* spans) {
    auto& sink = *reinterpret_cast<ProfileSink*>(base);
    if (sink.fail_write || iree_string_view_equal(metadata->content_type,
                                                  sink.fail_content_type)) {
      return iree_status_from_code(IREE_STATUS_DATA_LOSS);
    }
    if (sink.during_write) {
      auto callback = std::exchange(sink.during_write, {});
      callback();
    }
    EXPECT_EQ(sink.begins, sink.ends + 1);
    std::vector<uint8_t> contents;
    iree_const_byte_span_t joined;
    if (count > 1) {
      for (iree_host_size_t i = 0; i < count; ++i) {
        contents.insert(contents.end(), spans[i].data,
                        spans[i].data + spans[i].data_length);
      }
      joined = iree_make_const_byte_span(contents.data(), contents.size());
      spans = &joined;
      count = 1;
    }
    for (iree_host_size_t i = 0; i < count; ++i) {
      if (iree_string_view_equal(metadata->content_type,
                                 IREE_HAL_PROFILE_CONTENT_TYPE_QUEUE_EVENTS)) {
        auto* records = reinterpret_cast<const iree_hal_profile_queue_event_t*>(
            spans[i].data);
        for (size_t j = 0; j < spans[i].data_length / sizeof(*records); ++j) {
          EXPECT_EQ(records[j].queue_ordinal, metadata->queue_ordinal);
          EXPECT_EQ(records[j].stream_id, metadata->stream_id);
          sink.events.push_back(records[j]);
        }
      } else if (iree_string_view_equal(
                     metadata->content_type,
                     IREE_HAL_PROFILE_CONTENT_TYPE_DEVICES)) {
        auto* record =
            reinterpret_cast<const iree_hal_profile_device_record_t*>(
                spans[i].data);
        sink.devices.push_back(*record);
      } else if (iree_string_view_equal(metadata->content_type,
                                        IREE_HAL_PROFILE_CONTENT_TYPE_QUEUES)) {
        auto* record = reinterpret_cast<const iree_hal_profile_queue_record_t*>(
            spans[i].data);
        sink.queues.push_back(*record);
      } else if (iree_string_view_equal(
                     metadata->content_type,
                     IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLES)) {
        auto* record =
            reinterpret_cast<const iree_hal_profile_executable_record_t*>(
                spans[i].data);
        sink.executables.push_back(record->executable_id);
      } else if (iree_string_view_equal(
                     metadata->content_type,
                     IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLE_FUNCTIONS)) {
        size_t offset = 0;
        while (offset < spans[i].data_length) {
          iree_hal_profile_executable_function_record_t record;
          std::memcpy(&record, spans[i].data + offset, sizeof(record));
          sink.functions.emplace_back(
              reinterpret_cast<const char*>(spans[i].data + offset +
                                            sizeof(record)),
              record.name_length);
          offset += record.record_length;
        }
      } else if (iree_string_view_equal(
                     metadata->content_type,
                     IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLE_CODE_OBJECTS)) {
        iree_hal_profile_executable_code_object_record_t record;
        std::memcpy(&record, spans[i].data, sizeof(record));
        EXPECT_EQ(record.record_length, spans[i].data_length);
        EXPECT_EQ(record.data_length, spans[i].data_length - sizeof(record));
        sink.code_objects.push_back(record);
        sink.images.emplace_back(spans[i].data + sizeof(record),
                                 spans[i].data + spans[i].data_length);
      } else if (
          iree_string_view_equal(
              metadata->content_type,
              IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLE_CODE_OBJECT_LOADS)) {
        for (size_t offset = 0; offset < spans[i].data_length;) {
          iree_hal_profile_executable_code_object_load_record_t record;
          std::memcpy(&record, spans[i].data + offset, sizeof(record));
          sink.loads.push_back(record);
          offset += record.record_length;
        }
      } else if (iree_string_view_equal(
                     metadata->content_type,
                     IREE_HAL_PROFILE_CONTENT_TYPE_COMMAND_BUFFERS)) {
        auto* record =
            reinterpret_cast<const iree_hal_profile_command_buffer_record_t*>(
                spans[i].data);
        sink.commands.push_back(record->command_buffer_id);
      } else if (iree_string_view_equal(
                     metadata->content_type,
                     IREE_HAL_PROFILE_CONTENT_TYPE_DISPATCH_EVENTS)) {
        auto* records =
            reinterpret_cast<const iree_hal_profile_dispatch_event_t*>(
                spans[i].data);
        for (size_t j = 0; j < spans[i].data_length / sizeof(*records); ++j) {
          EXPECT_NE(std::find(sink.executables.begin(), sink.executables.end(),
                              records[j].executable_id),
                    sink.executables.end());
          sink.dispatches.push_back(records[j]);
        }
      } else if (iree_string_view_equal(
                     metadata->content_type,
                     IREE_HAL_PROFILE_CONTENT_TYPE_COUNTER_SAMPLES)) {
        for (size_t offset = 0; offset < spans[i].data_length;) {
          std::pair<iree_hal_profile_counter_sample_record_t, uint64_t> sample;
          std::memcpy(&sample.first, spans[i].data + offset,
                      sizeof(sample.first));
          EXPECT_EQ(sample.first.sample_value_count, 1u);
          std::memcpy(&sample.second,
                      spans[i].data + offset + sizeof(sample.first),
                      sizeof(sample.second));
          EXPECT_NE(std::find(sink.executables.begin(), sink.executables.end(),
                              sample.first.executable_id),
                    sink.executables.end());
          sink.samples.push_back(sample);
          sink.sample_dispatch_counts.push_back(sink.dispatches.size());
          offset += sample.first.record_length;
        }
      } else if (iree_string_view_equal(
                     metadata->content_type,
                     IREE_HAL_PROFILE_CONTENT_TYPE_COLLECTIONS)) {
        std::memcpy(&sink.collection, spans[i].data, sizeof(sink.collection));
      } else if (iree_string_view_equal(
                     metadata->content_type,
                     IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLE_TRACES)) {
        std::pair<iree_hal_profile_executable_trace_record_t, uint64_t> trace;
        EXPECT_EQ(spans[i].data_length,
                  sizeof(trace.first) + sizeof(trace.second));
        std::memcpy(&trace.first, spans[i].data, sizeof(trace.first));
        std::memcpy(&trace.second, spans[i].data + sizeof(trace.first),
                    sizeof(trace.second));
        sink.traces.push_back(trace);
      }
    }
    sink.dropped += metadata->dropped_record_count;
    if (iree_string_view_equal(metadata->content_type,
                               IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLES) &&
        (metadata->flags & IREE_HAL_PROFILE_CHUNK_FLAG_TRUNCATED)) {
      ++sink.incomplete_metadata;
      EXPECT_EQ(count, 0u);
      EXPECT_EQ(metadata->dropped_record_count, 0u);
    } else {
      EXPECT_EQ(metadata->dropped_record_count != 0,
                (metadata->flags & IREE_HAL_PROFILE_CHUNK_FLAG_TRUNCATED) != 0);
    }
    return iree_ok_status();
  }
  ProfileSink() {
    static const iree_hal_profile_sink_vtable_t vtable = {Destroy, Begin, Write,
                                                          End};
    iree_hal_resource_initialize(&vtable, &resource);
  }
};

// Opaque artifact dependency with a separately observable host lifetime.
struct ProfileImage {
  // Refcounted sequence header; metadata retains this instead of the
  // executable.
  iree_byte_sequence_t base;
  // Immutable source bytes exposed by the contiguous native-loader contract.
  std::array<uint8_t, 4> bytes = {0x7f, 'E', 'L', 'F'};
  // Shared observation survives a test's early return while capture owns bytes.
  std::shared_ptr<bool> destroyed;

  static iree_byte_sequence_t* Create(std::shared_ptr<bool> destroyed) {
    static const iree_byte_sequence_vtable_t vtable = {
        .destroy =
            [](iree_byte_sequence_t* base) {
              auto* self = reinterpret_cast<ProfileImage*>(base);
              *self->destroyed = true;
              delete self;
            },
        .enumerate =
            [](const iree_byte_sequence_t* base,
               iree_byte_sequence_segment_callback_t callback) {
              const auto* self = reinterpret_cast<const ProfileImage*>(base);
              return callback.fn(callback.user_data,
                                 iree_make_const_byte_span(self->bytes.data(),
                                                           self->bytes.size()));
            },
        .try_get_contiguous_span =
            [](const iree_byte_sequence_t* base,
               iree_const_byte_span_t* out_span) {
              const auto* self = reinterpret_cast<const ProfileImage*>(base);
              *out_span = iree_make_const_byte_span(self->bytes.data(),
                                                    self->bytes.size());
              return true;
            },
        .try_get_contiguous_range = nullptr,
    };
    auto* self = new ProfileImage;
    self->destroyed = std::move(destroyed);
    iree_byte_sequence_initialize(&vtable, self->bytes.size(), &self->base);
    return &self->base;
  }
};

// Reflection dependency with an observable code-owner destruction boundary.
// The profile implementation must copy names and retain no executable owner.
struct ReflectionExecutable {
  // Actual HAL resource passed through the public reflection API.
  iree_hal_executable_t base;
  // Source names become unavailable as soon as the executable is released.
  std::array<std::string, 2> names = {"first", "second"};
  // Reflection-only family identity; this dependency never executes work.
  iree_hal_queue_family_t family = {};
  // Confirms metadata owns no code or device resource reference.
  bool destroyed = false;
  // Observes final host-source release independently of executable destruction.
  std::shared_ptr<bool> image_destroyed = std::make_shared<bool>(false);
  // Admitted image facts consumed by profiling, with a nonzero original base.
  iree_hal_amd_gpu_image_t image = {
      .source = ProfileImage::Create(image_destroyed),
      .virtual_base = 0x400000,
      .byte_length = 0x1000,
  };
  // Distinct native placements of the same image, as for per-queue TSAN code.
  std::array<uint64_t, 2> load_addresses = {0x100000000ull, 0x200000000ull};

  ReflectionExecutable() {
    static const iree_hal_executable_vtable_t vtable = {
        .destroy =
            [](iree_hal_executable_t* base) {
              auto* self = reinterpret_cast<ReflectionExecutable*>(base);
              self->destroyed = true;
              self->names = {};
              iree_byte_sequence_release(self->image.source);
            },
        .function_count = [](iree_hal_executable_t*) -> iree_host_size_t {
          return 2;
        },
        .function_info =
            [](iree_hal_executable_t* base,
               iree_hal_executable_function_t token,
               iree_hal_executable_function_info_t* out_info) {
              auto* self = reinterpret_cast<ReflectionExecutable*>(base);
              *out_info = {};
              const auto& name = self->names[token.value];
              out_info->name = name.empty() ? iree_string_view_empty()
                                            : iree_make_string_view(
                                                  name.data(), name.size());
              out_info->workgroup_size[0] = 32;
              out_info->workgroup_size[1] = out_info->workgroup_size[2] = 1;
              return iree_ok_status();
            },
    };
    iree_hal_executable_initialize(&family, &vtable, &base);
  }

  iree_status_t Capture(iree_hal_amd_gpu_profile_executable_t** out_metadata) {
    return Capture(iree_allocator_system(), out_metadata);
  }

  iree_status_t Capture(iree_allocator_t host_allocator,
                        iree_hal_amd_gpu_profile_executable_t** out_metadata) {
    return iree_hal_amd_gpu_profile_executable_create(
        &base, &image, load_addresses.size(), load_addresses.data(),
        host_allocator, out_metadata);
  }
};

class GpuProfileTest : public ::testing::Test {
 protected:
  void SetUp() override {
    options_.data_families = IREE_HAL_DEVICE_PROFILING_DATA_QUEUE_EVENTS;
    options_.sink = sink_.base();
  }
  void TearDown() override {
    IREE_EXPECT_OK(iree_hal_amd_gpu_profile_end(profile_));
  }
  void Begin(uint64_t frequency = 0) {
    IREE_ASSERT_OK(iree_hal_amd_gpu_profile_begin(
        &options_, 37, 2, frequency, /*counters=*/nullptr, /*traces=*/nullptr,
        iree_allocator_system(), &profile_));
  }
  void Append(uint32_t queue = 0) {
    iree_hal_amd_gpu_profile_operation_t operation;
    iree_hal_amd_gpu_profile_operation_initialize(
        profile_, queue, IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_DISPATCH, 0, 1, 1,
        &operation);
    iree_hal_amd_gpu_profile_operation_record(profile_, &operation, true, 0);
  }
  // Sink outlives the retained session, including failure cleanup.
  ProfileSink sink_;
  // Optional allocation dependency, alive through session failure cleanup.
  ProfileAllocator allocator_;
  // Validated caller request for the internal session owner.
  iree_hal_device_profiling_options_t options_ = {};
  // Unique session consumed by teardown unless a test explicitly ends it.
  iree_hal_amd_gpu_profile_t* profile_ = nullptr;
};

// Family whose capture sets count one value or trace one partition. A result is
// a nonzero word followed by that value or by eight trace bytes.
struct CaptureDevice {
  // HAL device object seen by the capture API.
  iree_hal_resource_t resource;
  // Specification with captures enabled.
  iree_hal_queue_family_spec_t spec = {
      .flags = IREE_HAL_QUEUE_FAMILY_SPEC_FLAG_COMMAND_CAPTURES,
  };
  // Only family.
  iree_hal_queue_family_t family;
  // Live sets that hold the clocks.
  int clock_holder_count = 0;

  struct Set {
    // HAL object passed through the capture API.
    iree_hal_capture_set_t base;
    // Owner outliving the set.
    CaptureDevice* device;
    // Whether the set counts in |clock_holder_count|.
    bool holds_clocks;
  };

  CaptureDevice() {
    static const iree_hal_device_vtable_t vtable = [] {
      iree_hal_device_vtable_t value = {};
      value.query_capture_counters = QueryCounters;
      value.create_capture_set = CreateSet;
      return value;
    }();
    iree_hal_resource_initialize(&vtable, &resource);
    iree_hal_queue_family_initialize(reinterpret_cast<iree_hal_device_t*>(this),
                                     0, &spec, &family);
  }

  static iree_status_t QueryCounters(
      iree_hal_device_t*, const iree_hal_queue_family_t*,
      iree_host_size_t capacity, iree_hal_capture_counter_info_t* out_counters,
      iree_host_size_t* out_count) {
    *out_count = 1;
    if (!capacity) {
      return iree_status_from_code(IREE_STATUS_OUT_OF_RANGE);
    }
    *out_counters = {};
    out_counters->metric = IREE_HAL_CAPTURE_METRIC_SUBGROUPS;
    out_counters->unit = IREE_HAL_CAPTURE_UNIT_COUNT;
    out_counters->attribution = IREE_HAL_CAPTURE_ATTRIBUTION_INTERVAL;
    out_counters->value_count = 1;
    out_counters->name = IREE_SV("WAVES");
    return iree_ok_status();
  }

  static iree_status_t CreateSet(iree_hal_device_t* base,
                                 const iree_hal_queue_family_t* family,
                                 const iree_hal_capture_set_params_t* params,
                                 iree_hal_capture_set_t** out_set) {
    static const iree_hal_capture_set_counter_t counter = {0, 0, 1};
    static const iree_hal_capture_set_vtable_t vtable = {
        .destroy =
            [](iree_hal_capture_set_t* base) {
              auto* set = reinterpret_cast<Set*>(base);
              set->device->clock_holder_count -= set->holds_clocks;
              delete set;
            },
        .decode =
            [](const iree_hal_capture_set_t*, iree_const_byte_span_t result,
               iree_hal_capture_value_t* out_values,
               iree_hal_capture_result_flags_t* out_flags) {
              uint64_t words[2];
              EXPECT_EQ(result.data_length, sizeof(words));
              std::memcpy(words, result.data, sizeof(words));
              out_values[0].u64 = words[1];
              *out_flags = IREE_HAL_CAPTURE_RESULT_FLAG_NONE;
              return words[0] ? iree_ok_status()
                              : iree_status_from_code(IREE_STATUS_DATA_LOSS);
            },
        .decode_trace =
            [](const iree_hal_capture_set_t*, iree_const_byte_span_t result,
               iree_hal_capture_trace_partition_t* out_partitions,
               iree_hal_capture_result_flags_t* out_flags) {
              uint64_t state = 0;
              std::memcpy(&state, result.data, sizeof(state));
              out_partitions[0] = {.offset = 8, .length = 8};
              *out_flags = IREE_HAL_CAPTURE_RESULT_FLAG_NONE;
              return state ? iree_ok_status()
                           : iree_status_from_code(IREE_STATUS_DATA_LOSS);
            },
    };
    auto* device = reinterpret_cast<CaptureDevice*>(base);
    const bool holds_clocks =
        params->flags & IREE_HAL_CAPTURE_SET_FLAG_STABLE_CLOCKS;
    const bool is_trace = params->kind == IREE_HAL_CAPTURE_KIND_EXECUTION_TRACE;
    const iree_hal_capture_set_info_t info = {
        .kind = params->kind,
        .flags = params->flags,
        .counter_count = is_trace ? 0u : 1u,
        .counters = is_trace ? nullptr : &counter,
        .value_count = is_trace ? 0u : 1u,
        .trace = {.format = IREE_SV("amdgpu_att"),
                  .partition_count = is_trace ? 1u : 0u,
                  .is_verified = true},
        .result_length = 16,
        .result_alignment = 8,
    };
    auto* set = new Set{{}, device, holds_clocks};
    device->clock_holder_count += holds_clocks;
    iree_hal_capture_set_initialize(family, &info, &vtable, &set->base);
    *out_set = &set->base;
    return iree_ok_status();
  }
};

// Retirement of dispatches in a session that samples counters.
class GpuCounterProfileTest : public GpuProfileTest {
 protected:
  void SetUp() override {
    GpuProfileTest::SetUp();
    options_.data_families = IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS |
                             IREE_HAL_DEVICE_PROFILING_DATA_COUNTER_SAMPLES;
    IREE_ASSERT_OK(executable_.Capture(&metadata_));
    iree_hal_executable_release(&executable_.base);
  }

  void TearDown() override {
    iree_hal_amd_gpu_profile_executable_release(metadata_);
    GpuProfileTest::TearDown();
    EXPECT_EQ(device_.clock_holder_count, 0);
  }

  void BeginCounters() {
    const iree_hal_counter_profile_params_t params = {
        .options = &options_,
        .queue_family = &device_.family,
        .physical_device_ordinal = 0,
        .detects_contention = true,
    };
    iree_hal_counter_profile_t* counters = nullptr;
    IREE_ASSERT_OK(iree_hal_counter_profile_create(
        &params, iree_allocator_system(), &counters));
    iree_status_t status = iree_hal_amd_gpu_profile_begin(
        &options_, 37, 2, 100000000, counters, /*traces=*/nullptr,
        iree_allocator_system(), &profile_);
    iree_hal_counter_profile_release(counters);
    IREE_ASSERT_OK(status);
  }

  // Attribution of a dispatch of the session's only function.
  iree_hal_amd_gpu_profile_dispatch_t Dispatch() {
    iree_hal_amd_gpu_profile_dispatch_t dispatch = {
        .executable = metadata_,
        .event = iree_hal_profile_dispatch_event_default(),
    };
    dispatch.event.executable_id =
        iree_hal_amd_gpu_profile_executable_id(metadata_);
    dispatch.event.function_ordinal = 1;
    return dispatch;
  }

  // Retires one execution of a recording with a dispatch for each interval.
  // The intervals form one series.
  void CompleteRecording(
      std::vector<iree_hal_amd_gpu_profile_interval_t> intervals,
      iree_hal_amd_gpu_profile_operation_t operation) {
    auto record = iree_hal_profile_command_buffer_record_default();
    record.command_buffer_id = 51;
    iree_hal_amd_gpu_profile_commands_t* commands = nullptr;
    IREE_ASSERT_OK(iree_hal_amd_gpu_profile_commands_create(
        &record, iree_allocator_system(), &commands));
    uint64_t head_offset = 0;
    IREE_ASSERT_OK(iree_hal_amd_gpu_profile_commands_reserve_head(
        commands, 8, &head_offset));
    for (size_t i = 0; i < intervals.size(); ++i) {
      if (!intervals[i].omission) {
        intervals[i].head_offset = head_offset;
        intervals[i].sample_offset =
            iree_hal_amd_gpu_profile_commands_reserve_sample(commands, 8);
      }
      auto dispatch = Dispatch();
      dispatch.event.flags =
          IREE_HAL_PROFILE_DISPATCH_EVENT_FLAG_COMMAND_BUFFER;
      dispatch.event.command_buffer_id = record.command_buffer_id;
      dispatch.event.command_index = static_cast<uint32_t>(3 + i);
      IREE_ASSERT_OK(iree_hal_amd_gpu_profile_commands_append(
          commands, dispatch, intervals[i]));
    }
    operation.commands = commands;
    iree_hal_amd_gpu_profile_operation_complete(profile_, &operation,
                                                &operation.completion);
    iree_hal_amd_gpu_profile_commands_release(commands);
  }

  // Host-visible storage of one execution, laid out as a queue would.
  struct Storage {
    // Two timestamp pairs, then a head and two samples.
    alignas(16) uint64_t words[7] = {11, 12, 21, 22, 1, 100, 200};
  };

  iree_hal_amd_gpu_profile_operation_t Operation(const Storage& storage,
                                                 uint32_t dispatch_count,
                                                 uint32_t sampled_count) {
    iree_hal_amd_gpu_profile_operation_t operation;
    iree_hal_amd_gpu_profile_operation_initialize(
        profile_, 1, IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_EXECUTE, 0, 1,
        dispatch_count, &operation);
    operation.completion.samples =
        reinterpret_cast<const iree_hal_amd_gpu_profile_sample_t*>(
            storage.words);
    operation.completion.sample_stride =
        sizeof(iree_hal_amd_gpu_profile_sample_t);
    operation.completion.count = dispatch_count;
    operation.dispatch = Dispatch();
    operation.sampled_count = sampled_count;
    return operation;
  }

  // Family that owns the session's capture sets.
  CaptureDevice device_;
  // Source of |metadata_|, released during setup.
  ReflectionExecutable executable_;
  // Attribution shared by all dispatches of a test.
  iree_hal_amd_gpu_profile_executable_t* metadata_ = nullptr;
};

TEST_F(GpuCounterProfileTest, SamplesDescribeTheirDispatches) {
  ASSERT_NO_FATAL_FAILURE(BeginCounters());
  EXPECT_EQ(device_.clock_holder_count, 1);
  Storage storage;
  auto operation = Operation(storage, 2, 2);
  operation.event.submission_id = 9;
  ASSERT_NO_FATAL_FAILURE(
      CompleteRecording({{.index = 0}, {.index = 1}}, operation));
  storage = {};
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  ASSERT_EQ(sink_.dispatches.size(), 2u);
  ASSERT_EQ(sink_.samples.size(), 2u);
  for (uint32_t i = 0; i < 2; ++i) {
    const auto& event = sink_.dispatches[i];
    const auto& [sample, value] = sink_.samples[i];
    EXPECT_EQ(sink_.sample_dispatch_counts[i], 2u);
    EXPECT_EQ(value, 100u * (i + 1));
    EXPECT_EQ(sample.scope, IREE_HAL_PROFILE_COUNTER_SAMPLE_SCOPE_DISPATCH);
    EXPECT_EQ(sample.flags,
              IREE_HAL_PROFILE_COUNTER_SAMPLE_FLAG_DISPATCH_EVENT |
                  IREE_HAL_PROFILE_COUNTER_SAMPLE_FLAG_COMMAND_OPERATION |
                  IREE_HAL_PROFILE_COUNTER_SAMPLE_FLAG_DEVICE_TICK_RANGE);
    EXPECT_EQ(sample.dispatch_event_id, event.event_id);
    EXPECT_EQ(sample.submission_id, 9u);
    EXPECT_EQ(sample.command_buffer_id, 51u);
    EXPECT_EQ(sample.command_index, 3 + i);
    EXPECT_EQ(sample.executable_id, event.executable_id);
    EXPECT_EQ(sample.function_ordinal, 1u);
    EXPECT_EQ(sample.queue_ordinal, 1u);
    EXPECT_EQ(sample.stream_id, sink_.queues[1].stream_id);
    EXPECT_EQ(sample.start_tick, 10 * i + 11);
    EXPECT_EQ(sample.end_tick, 10 * i + 12);
  }
  EXPECT_EQ(sink_.collection.state, IREE_HAL_PROFILE_COLLECTION_STATE_COMPLETE);
  EXPECT_EQ(sink_.collection.selected_count, 2u);
  EXPECT_EQ(sink_.collection.delivered_count, 2u);
}

TEST_F(GpuCounterProfileTest, StorageHoldsEveryResultOrNone) {
  ASSERT_NO_FATAL_FAILURE(BeginCounters());
  Storage storage;
  auto operation = Operation(storage, 1, 1);
  EXPECT_EQ(iree_hal_amd_gpu_profile_capture_count(&operation), 1u);
  EXPECT_EQ(iree_hal_amd_gpu_profile_storage_length(&operation, 48), 64u);
  operation.sampled_count = 0;
  EXPECT_EQ(iree_hal_amd_gpu_profile_capture_count(&operation), 0u);
  EXPECT_EQ(iree_hal_amd_gpu_profile_storage_length(&operation, 48), 16u);
  // An execution writes all of its samples even if the session keeps fewer.
  auto record = iree_hal_profile_command_buffer_record_default();
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_commands_create(
      &record, iree_allocator_system(), &operation.commands));
  uint64_t head_offset = UINT64_MAX;
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_commands_reserve_head(
      operation.commands, 32, &head_offset));
  EXPECT_EQ(head_offset, 0u);
  for (uint32_t i = 0; i < 3; ++i) {
    iree_hal_amd_gpu_profile_interval_t interval = {.index = i};
    if (i == 2) {
      interval.omission = IREE_HAL_PROFILE_COLLECTION_REASON_LIMIT;
    } else {
      interval.sample_offset = iree_hal_amd_gpu_profile_commands_reserve_sample(
          operation.commands, 16);
      EXPECT_EQ(interval.sample_offset, 32 + 16 * i);
    }
    IREE_EXPECT_OK(iree_hal_amd_gpu_profile_commands_append(
        operation.commands, Dispatch(), interval));
  }
  operation.completion.count = 3;
  operation.sampled_count = 1;
  EXPECT_EQ(iree_hal_amd_gpu_profile_capture_count(&operation), 2u);
  EXPECT_EQ(iree_hal_amd_gpu_profile_storage_length(&operation, 48), 112u);
  iree_hal_amd_gpu_profile_commands_release(operation.commands);
}

TEST_F(GpuCounterProfileTest, EveryUnsampledDispatchKeepsItsReason) {
  ASSERT_NO_FATAL_FAILURE(BeginCounters());
  Storage storage;
  // One dispatch recorded without an interval and one whose interval the queue
  // skipped.
  auto operation = Operation(storage, 2, 0);
  operation.capture_omission = IREE_HAL_PROFILE_COLLECTION_REASON_CAPACITY;
  ASSERT_NO_FATAL_FAILURE(CompleteRecording(
      {{.omission = IREE_HAL_PROFILE_COLLECTION_REASON_APPLICATION_CAPTURE},
       {.index = 0}},
      operation));
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  EXPECT_EQ(sink_.collection.skipped_count, 2u);
  EXPECT_EQ(sink_.collection.lost_count, 0u);
  EXPECT_EQ(sink_.collection.reasons,
            IREE_HAL_PROFILE_COLLECTION_REASON_APPLICATION_CAPTURE |
                IREE_HAL_PROFILE_COLLECTION_REASON_CAPACITY);
  // One dispatch whose packets never completed and one past the sample limit.
  storage.words[4] = 0;
  ASSERT_NO_FATAL_FAILURE(CompleteRecording({{.index = 0}, {.index = 1}},
                                            Operation(storage, 2, 1)));
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  EXPECT_EQ(sink_.collection.state, IREE_HAL_PROFILE_COLLECTION_STATE_PARTIAL);
  EXPECT_EQ(sink_.collection.reasons,
            IREE_HAL_PROFILE_COLLECTION_REASON_APPLICATION_CAPTURE |
                IREE_HAL_PROFILE_COLLECTION_REASON_CAPACITY |
                IREE_HAL_PROFILE_COLLECTION_REASON_LIMIT |
                IREE_HAL_PROFILE_COLLECTION_REASON_INVALID_RESULT);
  EXPECT_EQ(sink_.collection.selected_count, 4u);
  EXPECT_EQ(sink_.collection.skipped_count, 2u);
  EXPECT_EQ(sink_.collection.lost_count, 2u);
  EXPECT_TRUE(sink_.samples.empty());
  // All four dispatches still have their own records.
  EXPECT_EQ(sink_.dispatches.size(), 4u);
}

TEST_F(GpuCounterProfileTest, DroppedDispatchesTakeTheirSamplesAlong) {
  options_.counter_samples.max_sample_count = 5000;
  ASSERT_NO_FATAL_FAILURE(BeginCounters());
  Storage storage;
  const auto operation = Operation(storage, 1, 1);
  for (uint32_t i = 0; i < 4097; ++i) {
    iree_hal_amd_gpu_profile_operation_complete(profile_, &operation,
                                                &operation.completion);
  }
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  EXPECT_EQ(sink_.dropped, 1u);
  EXPECT_EQ(sink_.dispatches.size(), 4096u);
  ASSERT_EQ(sink_.samples.size(), 4096u);
  EXPECT_EQ(sink_.samples.back().first.dispatch_event_id,
            sink_.dispatches.back().event_id);
  EXPECT_EQ(sink_.collection.state, IREE_HAL_PROFILE_COLLECTION_STATE_PARTIAL);
  EXPECT_EQ(sink_.collection.reasons,
            IREE_HAL_PROFILE_COLLECTION_REASON_CAPACITY);
  EXPECT_EQ(sink_.collection.selected_count, 4097u);
  EXPECT_EQ(sink_.collection.lost_count, 1u);
}

TEST_F(GpuCounterProfileTest, SamplesStandAloneWithoutDispatchEvents) {
  options_.data_families = IREE_HAL_DEVICE_PROFILING_DATA_COUNTER_SAMPLES;
  ASSERT_NO_FATAL_FAILURE(BeginCounters());
  EXPECT_TRUE(iree_hal_amd_gpu_profile_captures_dispatches(profile_));
  EXPECT_TRUE(iree_hal_amd_gpu_profile_timestamps_dispatches(profile_));
  Storage storage;
  const auto operation = Operation(storage, 1, 1);
  iree_hal_amd_gpu_profile_operation_complete(profile_, &operation,
                                              &operation.completion);
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  EXPECT_TRUE(sink_.dispatches.empty());
  ASSERT_EQ(sink_.samples.size(), 1u);
  const auto& sample = sink_.samples[0].first;
  EXPECT_FALSE(sample.flags &
               IREE_HAL_PROFILE_COUNTER_SAMPLE_FLAG_DISPATCH_EVENT);
  EXPECT_EQ(sample.dispatch_event_id, 0u);
  EXPECT_EQ(sample.start_tick, 11u);
  EXPECT_EQ(sample.end_tick, 12u);
}

TEST_F(GpuCounterProfileTest, EndReturnsTheClocksBeforeRecordingsDo) {
  ASSERT_NO_FATAL_FAILURE(BeginCounters());
  auto* counters = iree_hal_amd_gpu_profile_counters(profile_);
  ASSERT_NE(counters, nullptr);
  iree_hal_counter_profile_retain(counters);
  EXPECT_EQ(device_.clock_holder_count, 1);
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_end(profile_));
  profile_ = nullptr;
  EXPECT_EQ(device_.clock_holder_count, 0);
  EXPECT_TRUE(
      iree_hal_counter_profile_selects(counters, 51, 0, IREE_SV("first")));
  iree_hal_counter_profile_release(counters);
  // Sessions without samples have nothing to record.
  options_.data_families = IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS;
  ASSERT_NO_FATAL_FAILURE(Begin(100000000));
  EXPECT_EQ(iree_hal_amd_gpu_profile_counters(profile_), nullptr);
}

// Retirement of operations in a session that traces them.
class GpuTraceProfileTest : public GpuProfileTest {
 protected:
  void SetUp() override {
    GpuProfileTest::SetUp();
    options_.data_families = IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS |
                             IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_TRACES;
    for (size_t i = 0; i < metadata_.size(); ++i) {
      IREE_ASSERT_OK(executables_[i].Capture(&metadata_[i]));
      iree_hal_executable_release(&executables_[i].base);
    }
  }

  void TearDown() override {
    GpuProfileTest::TearDown();
    iree_hal_trace_profile_free(traces_.profile);
    for (auto* metadata : metadata_) {
      iree_hal_amd_gpu_profile_executable_release(metadata);
    }
  }

  void BeginTraces(uint64_t max_trace_count = 0) {
    options_.executable_traces.max_trace_count = max_trace_count;
    const iree_hal_trace_profile_params_t params = {
        .options = &options_,
        .queue_family = &device_.family,
    };
    IREE_ASSERT_OK(iree_hal_trace_profile_create(
        &params, iree_allocator_system(), &traces_.profile));
    traces_.address = 0x1000;
    traces_.result = iree_make_byte_span(result_.data(), sizeof(result_));
    IREE_ASSERT_OK(iree_hal_amd_gpu_profile_begin(
        &options_, 37, 2, 100000000, /*counters=*/nullptr, &traces_,
        iree_allocator_system(), &profile_));
  }

  iree_hal_amd_gpu_profile_dispatch_t Dispatch(size_t executable) {
    iree_hal_amd_gpu_profile_dispatch_t dispatch = {
        .executable = metadata_[executable],
        .event = iree_hal_profile_dispatch_event_default(),
    };
    dispatch.event.executable_id =
        iree_hal_amd_gpu_profile_executable_id(metadata_[executable]);
    dispatch.event.function_ordinal = static_cast<uint32_t>(executable);
    return dispatch;
  }

  iree_hal_amd_gpu_profile_operation_t DirectOperation() {
    iree_hal_amd_gpu_profile_operation_t operation;
    iree_hal_amd_gpu_profile_operation_initialize(
        profile_, 1, IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_DISPATCH, 0, 1, 1,
        &operation);
    operation.completion.count = 1;
    operation.dispatch = Dispatch(0);
    return operation;
  }

  // Creates a recording with one dispatch of function `first` and one of
  // function `second`, each in its own executable.
  void CreateCommands(iree_hal_amd_gpu_profile_commands_t** out_commands) {
    auto record = iree_hal_profile_command_buffer_record_default();
    record.command_buffer_id = 51;
    IREE_ASSERT_OK(iree_hal_amd_gpu_profile_commands_create(
        &record, iree_allocator_system(), out_commands));
    for (uint32_t i = 0; i < 2; ++i) {
      auto dispatch = Dispatch(i);
      dispatch.event.flags =
          IREE_HAL_PROFILE_DISPATCH_EVENT_FLAG_COMMAND_BUFFER;
      dispatch.event.command_buffer_id = record.command_buffer_id;
      dispatch.event.command_index = i;
      IREE_ASSERT_OK(iree_hal_amd_gpu_profile_commands_append(*out_commands,
                                                              dispatch, {}));
    }
  }

  iree_hal_amd_gpu_profile_operation_t RecordedOperation(
      iree_hal_amd_gpu_profile_commands_t* commands) {
    iree_hal_amd_gpu_profile_operation_t operation;
    iree_hal_amd_gpu_profile_operation_initialize(
        profile_, 1, IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_EXECUTE, 0, 1, 2,
        &operation);
    operation.event.command_buffer_id = 51;
    operation.commands = commands;
    operation.completion.count = 2;
    return operation;
  }

  void Complete(const iree_hal_amd_gpu_profile_operation_t& operation,
                uint64_t trace) {
    result_ = {1, trace};
    iree_hal_amd_gpu_profile_operation_complete(profile_, &operation,
                                                &operation.completion);
  }

  // Family that owns the session's capture set.
  CaptureDevice device_;
  // Sources of |metadata_|, released during setup.
  std::array<ReflectionExecutable, 2> executables_;
  // Attribution of the two functions.
  std::array<iree_hal_amd_gpu_profile_executable_t*, 2> metadata_ = {};
  // The session's one result.
  std::array<uint64_t, 2> result_ = {};
  // Traces of |profile_|, which they outlive.
  iree_hal_amd_gpu_profile_traces_t traces_ = {};
};

TEST_F(GpuTraceProfileTest, TraceOfADispatchNamesItsEvent) {
  ASSERT_NO_FATAL_FAILURE(BeginTraces(/*max_trace_count=*/2));
  for (uint64_t i = 1; i <= 3; ++i) {
    auto operation = DirectOperation();
    EXPECT_EQ(iree_hal_amd_gpu_profile_claim_trace(profile_, 0, &operation),
              i < 3);
    EXPECT_EQ(operation.traced, i < 3);
    ASSERT_NO_FATAL_FAILURE(Complete(operation, 100 * i));
    IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  }
  ASSERT_EQ(sink_.dispatches.size(), 3u);
  ASSERT_EQ(sink_.traces.size(), 2u);
  for (size_t i = 0; i < 2; ++i) {
    const auto& [trace, value] = sink_.traces[i];
    const auto& event = sink_.dispatches[i];
    EXPECT_EQ(value, 100 * (i + 1));
    EXPECT_EQ(trace.flags,
              IREE_HAL_PROFILE_EXECUTABLE_TRACE_FLAG_DISPATCH_EVENT);
    EXPECT_EQ(trace.trace_id, i + 1);
    EXPECT_EQ(trace.dispatch_event_id, event.event_id);
    EXPECT_EQ(trace.submission_id, event.submission_id);
    EXPECT_EQ(trace.executable_id, event.executable_id);
    EXPECT_EQ(trace.function_ordinal, event.function_ordinal);
    EXPECT_EQ(trace.command_buffer_id, 0u);
    EXPECT_EQ(trace.queue_ordinal, 1u);
    EXPECT_EQ(trace.stream_id, sink_.queues[1].stream_id);
  }
  EXPECT_EQ(sink_.collection.reasons, IREE_HAL_PROFILE_COLLECTION_REASON_LIMIT);
  EXPECT_EQ(sink_.collection.selected_count, 3u);
  EXPECT_EQ(sink_.collection.delivered_count, 2u);
}

TEST_F(GpuTraceProfileTest, TraceOfARecordingBringsAllItsExecutables) {
  // Only the second dispatch gets an event, but the trace shows both.
  options_.capture_filter.flags =
      IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_EXECUTABLE_FUNCTION_PATTERN;
  options_.capture_filter.executable_function_pattern = IREE_SV("sec*");
  ASSERT_NO_FATAL_FAILURE(BeginTraces());
  iree_hal_amd_gpu_profile_commands_t* commands = nullptr;
  ASSERT_NO_FATAL_FAILURE(CreateCommands(&commands));
  auto operation = RecordedOperation(commands);
  EXPECT_TRUE(iree_hal_amd_gpu_profile_claim_trace(profile_, 0, &operation));
  ASSERT_NO_FATAL_FAILURE(Complete(operation, 7));
  iree_hal_amd_gpu_profile_commands_release(commands);
  // The trace keeps what it needs across a failed flush.
  sink_.fail_content_type = IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLE_TRACES;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS,
                        iree_hal_amd_gpu_profile_flush(profile_));
  sink_.fail_content_type = {};
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  ASSERT_EQ(sink_.dispatches.size(), 1u);
  EXPECT_EQ(sink_.dispatches[0].command_index, 1u);
  EXPECT_EQ(sink_.executables.size(), 2u);
  EXPECT_EQ(sink_.commands, std::vector<uint64_t>({51}));
  ASSERT_EQ(sink_.traces.size(), 1u);
  const auto& [trace, value] = sink_.traces[0];
  EXPECT_EQ(value, 7u);
  EXPECT_EQ(trace.flags, IREE_HAL_PROFILE_EXECUTABLE_TRACE_FLAG_NONE);
  EXPECT_EQ(trace.command_buffer_id, 51u);
  EXPECT_EQ(trace.command_index, UINT32_MAX);
  EXPECT_EQ(trace.function_ordinal, UINT32_MAX);
  EXPECT_EQ(trace.executable_id, 0u);
  EXPECT_EQ(trace.submission_id, sink_.dispatches[0].submission_id);
  EXPECT_EQ(sink_.collection.state, IREE_HAL_PROFILE_COLLECTION_STATE_COMPLETE);
}

TEST_F(GpuTraceProfileTest, OperationsOutsideTheFilterAreNotSelected) {
  options_.capture_filter.flags =
      IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_COMMAND_INDEX;
  options_.capture_filter.command_index = 2;
  ASSERT_NO_FATAL_FAILURE(BeginTraces());
  iree_hal_amd_gpu_profile_commands_t* commands = nullptr;
  ASSERT_NO_FATAL_FAILURE(CreateCommands(&commands));
  auto operation = RecordedOperation(commands);
  EXPECT_FALSE(iree_hal_amd_gpu_profile_claim_trace(profile_, 0, &operation));
  ASSERT_NO_FATAL_FAILURE(Complete(operation, 7));
  iree_hal_amd_gpu_profile_commands_release(commands);
  // An operation without a dispatch has nothing to trace.
  iree_hal_amd_gpu_profile_operation_initialize(
      profile_, 1, IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_EXECUTE, 0, 1, 2,
      &operation);
  EXPECT_FALSE(iree_hal_amd_gpu_profile_claim_trace(profile_, 0, &operation));
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  EXPECT_TRUE(sink_.traces.empty());
  EXPECT_EQ(sink_.collection.selected_count, 0u);
}

TEST_F(GpuTraceProfileTest, UnusedClaimsAreGivenBack) {
  ASSERT_NO_FATAL_FAILURE(BeginTraces());
  // The queue did not accept this one.
  auto operation = DirectOperation();
  EXPECT_TRUE(iree_hal_amd_gpu_profile_claim_trace(profile_, 0, &operation));
  iree_hal_amd_gpu_profile_operation_cancel(profile_, &operation);
  EXPECT_FALSE(operation.traced);
  iree_hal_amd_gpu_profile_operation_cancel(profile_, &operation);
  iree_hal_amd_gpu_profile_operation_cancel(profile_, nullptr);
  // This one failed before it reached the device.
  operation = DirectOperation();
  EXPECT_TRUE(iree_hal_amd_gpu_profile_claim_trace(profile_, 0, &operation));
  iree_hal_amd_gpu_profile_operation_record(profile_, &operation, false, 0);
  // This one cannot be traced.
  operation = DirectOperation();
  EXPECT_FALSE(iree_hal_amd_gpu_profile_claim_trace(
      profile_, IREE_HAL_PROFILE_COLLECTION_REASON_APPLICATION_CAPTURE,
      &operation));
  // This one ran but wrote no result.
  operation = DirectOperation();
  EXPECT_TRUE(iree_hal_amd_gpu_profile_claim_trace(profile_, 0, &operation));
  iree_hal_amd_gpu_profile_operation_record(profile_, &operation, true, 0);
  result_ = {};
  iree_hal_amd_gpu_profile_operation_complete(profile_, &operation,
                                              &operation.completion);
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  EXPECT_TRUE(sink_.traces.empty());
  EXPECT_EQ(sink_.collection.reasons,
            IREE_HAL_PROFILE_COLLECTION_REASON_APPLICATION_CAPTURE |
                IREE_HAL_PROFILE_COLLECTION_REASON_INVALID_RESULT);
  EXPECT_EQ(sink_.collection.skipped_count, 1u);
  EXPECT_EQ(sink_.collection.lost_count, 1u);
}

TEST_F(GpuTraceProfileTest, TraceWithoutItsDispatchIsLost) {
  ASSERT_NO_FATAL_FAILURE(BeginTraces());
  // Fill the queue's dispatch stream.
  auto operation = DirectOperation();
  for (int i = 0; i < 4096; ++i) {
    iree_hal_amd_gpu_profile_operation_complete(profile_, &operation,
                                                &operation.completion);
  }
  EXPECT_TRUE(iree_hal_amd_gpu_profile_claim_trace(profile_, 0, &operation));
  ASSERT_NO_FATAL_FAILURE(Complete(operation, 7));
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  EXPECT_TRUE(sink_.traces.empty());
  EXPECT_EQ(sink_.collection.reasons,
            IREE_HAL_PROFILE_COLLECTION_REASON_CAPACITY);
  EXPECT_EQ(sink_.collection.lost_count, 1u);
}

TEST_F(GpuTraceProfileTest, EndWithAnUnwrittenTraceReleasesItsRecording) {
  ASSERT_NO_FATAL_FAILURE(BeginTraces());
  iree_hal_amd_gpu_profile_commands_t* commands = nullptr;
  ASSERT_NO_FATAL_FAILURE(CreateCommands(&commands));
  auto operation = RecordedOperation(commands);
  EXPECT_TRUE(iree_hal_amd_gpu_profile_claim_trace(profile_, 0, &operation));
  ASSERT_NO_FATAL_FAILURE(Complete(operation, 7));
  iree_hal_amd_gpu_profile_commands_release(commands);
  sink_.fail_content_type = IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLE_TRACES;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS,
                        iree_hal_amd_gpu_profile_end(profile_));
  profile_ = nullptr;
  EXPECT_TRUE(sink_.traces.empty());
}

TEST_F(GpuProfileTest, IdentitiesAndObservedAdmission) {
  ASSERT_NO_FATAL_FAILURE(Begin());
  ASSERT_EQ(sink_.devices.size(), 1u);
  EXPECT_EQ(sink_.devices[0].queue_count, 2u);
  EXPECT_EQ(sink_.devices[0].timestamp_frequency_hz, 0u);
  ASSERT_EQ(sink_.queues.size(), 2u);
  EXPECT_NE(sink_.queues[0].stream_id, sink_.queues[1].stream_id);
  iree_hal_amd_gpu_profile_operation_t operation;
  iree_hal_amd_gpu_profile_operation_initialize(
      profile_, 1, IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_EXECUTE, 2, 3, 1000,
      &operation);
  iree_hal_amd_gpu_profile_operation_defer(&operation);
  iree_hal_amd_gpu_profile_operation_record(profile_, &operation, true, 2);
  iree_hal_amd_gpu_profile_operation_record(profile_, &operation, true, 0);
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  ASSERT_EQ(sink_.events.size(), 1u);
  const auto& event = sink_.events[0];
  EXPECT_EQ(event.record_length, sizeof(event));
  EXPECT_EQ(event.queue_ordinal, 1u);
  EXPECT_EQ(event.stream_id, sink_.queues[1].stream_id);
  EXPECT_EQ(event.wait_count, 2u);
  EXPECT_EQ(event.signal_count, 3u);
  EXPECT_EQ(event.barrier_count, 2u);
  EXPECT_EQ(event.operation_count, 1000u);
  EXPECT_EQ(event.dependency_strategy,
            IREE_HAL_PROFILE_QUEUE_DEPENDENCY_STRATEGY_SOFTWARE_DEFER);
  EXPECT_GE(event.ready_host_time_ns, event.host_time_ns);

  iree_hal_amd_gpu_profile_operation_initialize(
      profile_, 0, IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_BARRIER, 1, 1, 0,
      &operation);
  iree_hal_amd_gpu_profile_operation_record(profile_, &operation, false, 0);
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  EXPECT_EQ(sink_.events.back().ready_host_time_ns, 0);
}

TEST_F(GpuProfileTest, FailedSnapshotRetriesWithoutBlockingProducer) {
  ASSERT_NO_FATAL_FAILURE(Begin());
  Append();
  sink_.fail_write = true;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS,
                        iree_hal_amd_gpu_profile_flush(profile_));
  sink_.fail_write = false;
  sink_.during_write = [&] { Append(); };
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  ASSERT_EQ(sink_.events.size(), 1u);
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  ASSERT_EQ(sink_.events.size(), 2u);
  EXPECT_EQ(sink_.events[0].event_id + 1, sink_.events[1].event_id);
  EXPECT_EQ(sink_.events[0].submission_id + 1, sink_.events[1].submission_id);
}

TEST_F(GpuProfileTest, AddedCoordinatePreservesPriorRecordsAndIdentity) {
  ASSERT_NO_FATAL_FAILURE(Begin());
  Append(0);
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_register_queue(profile_, 255));
  Append(255);
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_register_queue(profile_, 255));
  Append(255);
  Append(0);
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  ASSERT_EQ(sink_.queues.size(), 3u);
  EXPECT_EQ(sink_.queues.back().queue_ordinal, 255u);
  EXPECT_EQ(sink_.devices.back().queue_count, 3u);
  ASSERT_EQ(sink_.events.size(), 4u);
  EXPECT_EQ(sink_.events[0].queue_ordinal, 0u);
  EXPECT_EQ(sink_.events[1].submission_id, 2u);
  EXPECT_EQ(sink_.events[2].queue_ordinal, 255u);
  EXPECT_EQ(sink_.events[2].submission_id, 1u);
  EXPECT_EQ(sink_.events[3].submission_id, 2u);
}

TEST_F(GpuProfileTest, FailedStreamMetadataRetriesBeforeReferringEvents) {
  ASSERT_NO_FATAL_FAILURE(Begin());
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_register_queue(profile_, 2));
  Append(2);
  sink_.fail_content_type = IREE_HAL_PROFILE_CONTENT_TYPE_QUEUES;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS,
                        iree_hal_amd_gpu_profile_flush(profile_));
  EXPECT_EQ(sink_.queues.size(), 2u);
  EXPECT_TRUE(sink_.events.empty());
  sink_.fail_content_type = IREE_HAL_PROFILE_CONTENT_TYPE_DEVICES;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS,
                        iree_hal_amd_gpu_profile_flush(profile_));
  EXPECT_EQ(sink_.queues.size(), 3u);
  EXPECT_EQ(sink_.devices.back().queue_count, 2u);
  EXPECT_TRUE(sink_.events.empty());
  Append(0);
  sink_.fail_content_type = {};
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  EXPECT_EQ(sink_.queues.size(), 3u);
  ASSERT_EQ(sink_.events.size(), 2u);
  EXPECT_EQ(sink_.events[0].queue_ordinal, 0u);
  EXPECT_EQ(sink_.events[1].queue_ordinal, 2u);
  EXPECT_EQ(sink_.devices.back().queue_count, 3u);
}

TEST_F(GpuProfileTest, RegistrationProgressesDuringBlockedFlush) {
  ASSERT_NO_FATAL_FAILURE(Begin());
  Append(0);
  std::barrier<> sink_entered(2);
  std::barrier<> producer_finished(2);
  std::thread producer([&] {
    sink_entered.arrive_and_wait();
    iree_status_t status =
        iree_hal_amd_gpu_profile_register_queue(profile_, 255);
    if (iree_status_is_ok(status)) {
      Append(255);
    }
    IREE_EXPECT_OK(status);
    Append(0);
    producer_finished.arrive_and_wait();
  });
  sink_.during_write = [&] {
    sink_entered.arrive_and_wait();
    producer_finished.arrive_and_wait();
  };
  IREE_EXPECT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  producer.join();
  // The current flush owns its original directory and event snapshots.
  EXPECT_EQ(sink_.queues.size(), 2u);
  EXPECT_EQ(sink_.events.size(), 1u);
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  ASSERT_EQ(sink_.queues.size(), 3u);
  EXPECT_EQ(sink_.queues.back().queue_ordinal, 255u);
  EXPECT_EQ(sink_.devices.back().queue_count, 3u);
  ASSERT_EQ(sink_.events.size(), 3u);
  EXPECT_EQ(sink_.events[1].queue_ordinal, 0u);
  EXPECT_EQ(sink_.events[2].queue_ordinal, 255u);
}

TEST_F(GpuProfileTest, RegistrationAllocationDoesNotBlockFlushOrLoseHistory) {
  auto& allocator = allocator_;
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_begin(
      &options_, 37, 2, 0, /*counters=*/nullptr, /*traces=*/nullptr,
      allocator.allocator(), &profile_));
  Append(0);
  allocator.before_allocate = [&] {
    IREE_EXPECT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  };
  allocator.fail = true;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        iree_hal_amd_gpu_profile_register_queue(profile_, 255));
  EXPECT_EQ(sink_.events.size(), 1u);
  EXPECT_EQ(sink_.queues.size(), 2u);
  allocator.fail = false;
  allocator.before_allocate = {};
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_register_queue(profile_, 255));
  Append(255);
  const uint32_t allocations = allocator.allocation_count;
  IREE_EXPECT_OK(iree_hal_amd_gpu_profile_end(profile_));
  profile_ = nullptr;
  EXPECT_EQ(allocator.allocation_count, allocations);
  ASSERT_EQ(sink_.events.size(), 2u);
  EXPECT_EQ(sink_.events.back().queue_ordinal, 255u);
  EXPECT_EQ(sink_.queues.size(), 3u);
}

TEST_F(GpuProfileTest, RegistrationOverlapsFlushAndExistingProducer) {
  ASSERT_NO_FATAL_FAILURE(Begin());
  std::barrier<> start(3);
  std::thread producer([&] {
    start.arrive_and_wait();
    for (uint32_t i = 0; i < 512; ++i) {
      Append(0);
    }
  });
  std::thread registrar([&] {
    start.arrive_and_wait();
    for (uint32_t i = 2; i < 10; ++i) {
      IREE_ASSERT_OK(iree_hal_amd_gpu_profile_register_queue(profile_, i));
      for (uint32_t j = 0; j < 32; ++j) {
        Append(i);
      }
    }
  });
  start.arrive_and_wait();
  for (uint32_t i = 0; i < 64; ++i) {
    IREE_EXPECT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  }
  producer.join();
  registrar.join();
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  EXPECT_EQ(sink_.events.size(), 512u + 8u * 32u);
  EXPECT_EQ(sink_.dropped, 0u);
  EXPECT_EQ(sink_.queues.size(), 10u);
}

TEST_F(GpuProfileTest,
       BoundedConcurrentStreamsAccountEveryDropAndReuseStorage) {
  ASSERT_NO_FATAL_FAILURE(Begin());
  constexpr size_t kOperations = 8193;
  std::array<std::thread, 2> threads;
  for (uint32_t i = 0; i < threads.size(); ++i) {
    threads[i] = std::thread([&, i] {
      for (size_t j = 0; j < kOperations; ++j) {
        Append(i);
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  EXPECT_GT(sink_.dropped, 0u);
  EXPECT_EQ(sink_.events.size() + sink_.dropped, 2 * kOperations);
  const size_t first_count = sink_.events.size();
  const uint64_t first_dropped = sink_.dropped;
  Append(0);
  Append(1);
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  EXPECT_EQ(sink_.events.size(), first_count + 2);
  EXPECT_EQ(sink_.dropped, first_dropped);
}

TEST_F(GpuProfileTest, FailedEndStillClosesSessionAndReleasesSink) {
  options_.data_families |= IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_METADATA;
  ASSERT_NO_FATAL_FAILURE(Begin());
  Append();
  ReflectionExecutable executable;
  iree_hal_amd_gpu_profile_executable_t* metadata = nullptr;
  IREE_ASSERT_OK(executable.Capture(&metadata));
  iree_hal_executable_release(&executable.base);
  iree_hal_amd_gpu_profile_operation_t operation;
  iree_hal_amd_gpu_profile_operation_initialize(
      profile_, 0, IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_DISPATCH, 0, 1, 1,
      &operation);
  operation.dispatch = {metadata, iree_hal_profile_dispatch_event_default()};
  operation.dispatch.event.executable_id =
      iree_hal_amd_gpu_profile_executable_id(metadata);
  operation.completion.count = 1;
  iree_hal_amd_gpu_profile_operation_complete(profile_, &operation,
                                              &operation.completion);
  iree_hal_amd_gpu_profile_executable_release(metadata);
  EXPECT_FALSE(*executable.image_destroyed);
  sink_.fail_write = true;
  auto* profile = profile_;
  profile_ = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS,
                        iree_hal_amd_gpu_profile_end(profile));
  EXPECT_EQ(sink_.ends, 1);
  EXPECT_EQ(sink_.end_status, IREE_STATUS_DATA_LOSS);
  EXPECT_TRUE(*executable.image_destroyed);
  sink_.fail_write = false;
  ASSERT_NO_FATAL_FAILURE(Begin());
}

TEST_F(GpuProfileTest, FailedMetadataClosesBegunSession) {
  sink_.fail_write = true;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_DATA_LOSS,
      iree_hal_amd_gpu_profile_begin(&options_, 37, 2, 0, /*counters=*/nullptr,
                                     /*traces=*/nullptr,
                                     iree_allocator_system(), &profile_));
  EXPECT_EQ(profile_, nullptr);
  EXPECT_EQ(sink_.begins, 1);
  EXPECT_EQ(sink_.ends, 1);
}

TEST_F(GpuProfileTest, UnsupportedDataDoesNotStartSinkSession) {
  options_.data_families |= IREE_HAL_DEVICE_PROFILING_DATA_COUNTER_SAMPLES;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_UNIMPLEMENTED,
      iree_hal_amd_gpu_profile_begin(&options_, 37, 2, 0, /*counters=*/nullptr,
                                     /*traces=*/nullptr,
                                     iree_allocator_system(), &profile_));
  EXPECT_EQ(profile_, nullptr);
  EXPECT_EQ(sink_.begins, 0);
}

TEST_F(GpuProfileTest, DispatchClockMustBeEstablishedBeforeBeginning) {
  options_.data_families = IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_UNIMPLEMENTED,
      iree_hal_amd_gpu_profile_begin(&options_, 37, 2, 0, /*counters=*/nullptr,
                                     /*traces=*/nullptr,
                                     iree_allocator_system(), &profile_));
  EXPECT_EQ(sink_.begins, 0);
  EXPECT_EQ(profile_, nullptr);
}

TEST_F(GpuProfileTest, EveryFilterPredicateCombinesAndOwnsItsPattern) {
  options_.data_families = IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS;
  constexpr uint32_t kPattern =
      IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_EXECUTABLE_FUNCTION_PATTERN;
  constexpr uint32_t kCommandBuffer =
      IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_COMMAND_BUFFER_ID;
  constexpr uint32_t kCommand =
      IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_COMMAND_INDEX;
  constexpr uint32_t kDevice =
      IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_PHYSICAL_DEVICE_ORDINAL;
  constexpr uint32_t kQueue =
      IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_QUEUE_ORDINAL;
  for (uint32_t flags = 0; flags < 32; ++flags) {
    SCOPED_TRACE(flags);
    std::string pattern = "sec*";
    options_.capture_filter = {
        .flags = flags,
        .executable_function_pattern =
            iree_make_string_view(pattern.data(), pattern.size()),
        .command_buffer_id = 51,
        .command_index = 7,
        .physical_device_ordinal = 0,
        .queue_ordinal = 1,
    };
    ASSERT_NO_FATAL_FAILURE(Begin(100000000));
    pattern.assign("gone");
    EXPECT_TRUE(iree_hal_amd_gpu_profile_captures_dispatch(profile_, 1, 51, 7,
                                                           IREE_SV("second")));
    EXPECT_EQ(iree_hal_amd_gpu_profile_captures_dispatch(profile_, 1, 51, 7,
                                                         IREE_SV("first")),
              !(flags & kPattern));
    EXPECT_EQ(iree_hal_amd_gpu_profile_captures_dispatch(profile_, 1, 52, 7,
                                                         IREE_SV("second")),
              !(flags & kCommandBuffer));
    EXPECT_EQ(iree_hal_amd_gpu_profile_captures_dispatch(profile_, 1, 51, 8,
                                                         IREE_SV("second")),
              !(flags & kCommand));
    EXPECT_EQ(iree_hal_amd_gpu_profile_captures_dispatch(profile_, 0, 51, 7,
                                                         IREE_SV("second")),
              !(flags & kQueue));
    EXPECT_EQ(iree_hal_amd_gpu_profile_captures_dispatch(profile_, 1, 0, 7,
                                                         IREE_SV("second")),
              !(flags & (kCommandBuffer | kCommand)));
    EXPECT_TRUE(iree_hal_amd_gpu_profile_captures_commands(profile_, 1, 51));
    EXPECT_EQ(iree_hal_amd_gpu_profile_captures_commands(profile_, 0, 52),
              !(flags & (kQueue | kCommandBuffer)));
    IREE_ASSERT_OK(iree_hal_amd_gpu_profile_end(profile_));
    profile_ = nullptr;
    options_.capture_filter.physical_device_ordinal = 1;
    options_.capture_filter.executable_function_pattern = IREE_SV("sec*");
    ASSERT_NO_FATAL_FAILURE(Begin(100000000));
    EXPECT_EQ(iree_hal_amd_gpu_profile_captures_dispatch(profile_, 1, 51, 7,
                                                         IREE_SV("second")),
              !(flags & kDevice));
    EXPECT_EQ(iree_hal_amd_gpu_profile_captures_commands(profile_, 1, 51),
              !(flags & kDevice));
    IREE_ASSERT_OK(iree_hal_amd_gpu_profile_end(profile_));
    profile_ = nullptr;
  }
}

TEST_F(GpuProfileTest, ExcludedCommandsUseNoRingCreditOrExecutableLifetime) {
  options_.data_families = IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS;
  options_.capture_filter = {
      .flags = IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_EXECUTABLE_FUNCTION_PATTERN,
      .executable_function_pattern = IREE_SV("second"),
  };
  ASSERT_NO_FATAL_FAILURE(Begin(100000000));
  ReflectionExecutable executable;
  iree_hal_amd_gpu_profile_executable_t* metadata = nullptr;
  IREE_ASSERT_OK(executable.Capture(&metadata));
  iree_hal_executable_release(&executable.base);
  ASSERT_TRUE(executable.destroyed);
  auto record = iree_hal_profile_command_buffer_record_default();
  record.command_buffer_id = 51;
  iree_hal_amd_gpu_profile_commands_t* commands = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_commands_create(
      &record, iree_allocator_system(), &commands));
  for (uint32_t i = 0; i < 2; ++i) {
    iree_hal_amd_gpu_profile_dispatch_t dispatch = {
        .executable = metadata,
        .event = iree_hal_profile_dispatch_event_default(),
    };
    dispatch.event.executable_id =
        iree_hal_amd_gpu_profile_executable_id(metadata);
    dispatch.event.command_buffer_id = 51;
    dispatch.event.command_index = i + 3;
    dispatch.event.function_ordinal = i;
    IREE_ASSERT_OK(
        iree_hal_amd_gpu_profile_commands_append(commands, dispatch, {}));
  }
  iree_hal_amd_gpu_profile_executable_release(metadata);
  iree_hal_amd_gpu_profile_sample_t samples[] = {{111, 222}, {333, 444}};
  iree_hal_amd_gpu_profile_operation_t operation;
  iree_hal_amd_gpu_profile_operation_initialize(
      profile_, 0, IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_EXECUTE, 0, 1, 2,
      &operation);
  operation.commands = commands;
  operation.completion.samples = samples;
  operation.completion.sample_stride = sizeof(samples[0]);
  operation.completion.count = 2;
  for (uint32_t i = 0; i < 4096; ++i) {
    iree_hal_amd_gpu_profile_operation_complete(profile_, &operation,
                                                &operation.completion);
  }
  operation.completion.count = 1;
  iree_hal_amd_gpu_profile_operation_complete(profile_, &operation,
                                              &operation.completion);
  iree_hal_amd_gpu_profile_commands_release(commands);
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  EXPECT_EQ(sink_.dropped, 0u);
  ASSERT_EQ(sink_.dispatches.size(), 4096u);
  for (const auto& event : sink_.dispatches) {
    EXPECT_EQ(event.function_ordinal, 1u);
    EXPECT_EQ(event.command_index, 4u);
    EXPECT_EQ(event.start_tick, 333u);
    EXPECT_EQ(event.end_tick, 444u);
  }
  EXPECT_TRUE(*executable.image_destroyed);
}

TEST_F(GpuProfileTest, CompletedSamplesAndMetadataOutliveTheirOriginalOwners) {
  options_.data_families = IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS;
  ASSERT_NO_FATAL_FAILURE(Begin(100000000));
  EXPECT_EQ(sink_.devices[0].timestamp_frequency_hz, 100000000u);
  ReflectionExecutable executable;
  iree_hal_amd_gpu_profile_executable_t* metadata = nullptr;
  IREE_ASSERT_OK(executable.Capture(&metadata));
  iree_hal_executable_release(&executable.base);
  ASSERT_TRUE(executable.destroyed);
  EXPECT_FALSE(*executable.image_destroyed);
  auto record = iree_hal_profile_command_buffer_record_default();
  record.command_buffer_id = 51;
  iree_hal_amd_gpu_profile_commands_t* commands = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_commands_create(
      &record, iree_allocator_system(), &commands));
  iree_hal_amd_gpu_profile_dispatch_t dispatch = {
      .executable = metadata,
      .event = iree_hal_profile_dispatch_event_default(),
  };
  dispatch.event.executable_id =
      iree_hal_amd_gpu_profile_executable_id(metadata);
  dispatch.event.command_buffer_id = 51;
  IREE_ASSERT_OK(
      iree_hal_amd_gpu_profile_commands_append(commands, dispatch, {}));
  iree_hal_amd_gpu_profile_executable_release(metadata);
  iree_hal_amd_gpu_profile_sample_t sample = {123, 456};
  iree_hal_amd_gpu_profile_operation_t operation;
  iree_hal_amd_gpu_profile_operation_initialize(
      profile_, 0, IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_EXECUTE, 0, 1, 1,
      &operation);
  operation.commands = commands;
  operation.completion.samples = &sample;
  operation.completion.count = 1;
  operation.completion.sample_stride = sizeof(sample);
  iree_hal_amd_gpu_profile_operation_complete(profile_, &operation,
                                              &operation.completion);
  sample = {};
  iree_hal_amd_gpu_profile_commands_release(commands);
  sink_.fail_content_type =
      IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLE_CODE_OBJECTS;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS,
                        iree_hal_amd_gpu_profile_flush(profile_));
  EXPECT_FALSE(*executable.image_destroyed);
  EXPECT_TRUE(sink_.dispatches.empty());
  sink_.fail_content_type = {};
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  ASSERT_EQ(sink_.dispatches.size(), 1u);
  EXPECT_EQ(sink_.dispatches[0].start_tick, 123u);
  EXPECT_EQ(sink_.dispatches[0].end_tick, 456u);
  EXPECT_EQ(sink_.commands, std::vector<uint64_t>({51}));
  EXPECT_EQ(sink_.functions,
            std::vector<std::string>({"first", "second", "first", "second"}));
  EXPECT_TRUE(*executable.image_destroyed);
  ASSERT_EQ(sink_.code_objects.size(), 1u);
  const auto& code_object = sink_.code_objects[0];
  EXPECT_EQ(code_object.executable_id, sink_.dispatches[0].executable_id);
  EXPECT_EQ(sink_.images[0], std::vector<uint8_t>({0x7f, 'E', 'L', 'F'}));
  ASSERT_EQ(sink_.loads.size(), 2u);
  for (size_t i = 0; i < sink_.loads.size(); ++i) {
    EXPECT_EQ(sink_.loads[i].executable_id, code_object.executable_id);
    EXPECT_EQ(sink_.loads[i].code_object_id, code_object.code_object_id);
    EXPECT_EQ(sink_.loads[i].physical_device_ordinal, 0u);
    EXPECT_EQ(sink_.loads[i].load_delta,
              executable.load_addresses[i] - executable.image.virtual_base);
    EXPECT_EQ(sink_.loads[i].load_size, executable.image.byte_length);
  }
  EXPECT_TRUE(sink_.events.empty());
}

TEST_F(GpuProfileTest, PlacementHistoryGrowsDuringFlushWithoutRepeatingImages) {
  options_.data_families = IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_METADATA;
  ASSERT_NO_FATAL_FAILURE(Begin());
  ReflectionExecutable executable;
  iree_hal_amd_gpu_profile_executable_t* metadata = nullptr;
  IREE_ASSERT_OK(executable.Capture(&metadata));
  iree_hal_amd_gpu_profile_operation_t operation;
  iree_hal_amd_gpu_profile_operation_initialize(
      profile_, 0, IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_DISPATCH, 0, 1, 1,
      &operation);
  operation.dispatch = {metadata, iree_hal_profile_dispatch_event_default()};
  operation.completion.count = 1;
  std::barrier<> start(2);
  std::thread placements([&] {
    start.arrive_and_wait();
    for (uint64_t i = 0; i < 64; ++i) {
      IREE_EXPECT_OK(iree_hal_amd_gpu_profile_executable_add_load(
          metadata, executable.image.virtual_base, executable.image.byte_length,
          0x300000000ull + i * 0x1000));
    }
  });
  start.arrive_and_wait();
  for (uint32_t i = 0; i < 64; ++i) {
    iree_hal_amd_gpu_profile_operation_complete(profile_, &operation,
                                                &operation.completion);
    IREE_EXPECT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  }
  placements.join();
  iree_hal_amd_gpu_profile_operation_complete(profile_, &operation,
                                              &operation.completion);
  sink_.fail_content_type =
      IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLE_CODE_OBJECT_LOADS;
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_executable_add_load(
      metadata, executable.image.virtual_base, executable.image.byte_length,
      0x400000000ull));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS,
                        iree_hal_amd_gpu_profile_flush(profile_));
  sink_.fail_content_type = {};
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  EXPECT_EQ(sink_.code_objects.size(), 1u);
  ASSERT_EQ(sink_.loads.size(), 67u);
  for (uint64_t i = 0; i < 64; ++i) {
    EXPECT_EQ(sink_.loads[i + 2].load_delta,
              0x300000000ull + i * 0x1000 - executable.image.virtual_base);
  }
  EXPECT_EQ(sink_.loads.back().load_delta,
            0x400000000ull - executable.image.virtual_base);
  iree_hal_amd_gpu_profile_executable_release(metadata);
  iree_hal_executable_release(&executable.base);
}

TEST_F(GpuProfileTest, PlacementGrowthProgressesDuringBlockedLoadOutput) {
  options_.data_families = IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_METADATA;
  ASSERT_NO_FATAL_FAILURE(Begin());
  ReflectionExecutable executable;
  iree_hal_amd_gpu_profile_executable_t* metadata = nullptr;
  IREE_ASSERT_OK(executable.Capture(&metadata));
  iree_hal_amd_gpu_profile_operation_t operation;
  iree_hal_amd_gpu_profile_operation_initialize(
      profile_, 0, IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_DISPATCH, 0, 1, 1,
      &operation);
  operation.dispatch = {metadata, iree_hal_profile_dispatch_event_default()};
  operation.completion.count = 1;
  iree_hal_amd_gpu_profile_operation_complete(profile_, &operation,
                                              &operation.completion);
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  const auto append_load = [&](uint64_t index) {
    IREE_EXPECT_OK(iree_hal_amd_gpu_profile_executable_add_load(
        metadata, executable.image.virtual_base, executable.image.byte_length,
        0x300000000ull + index * 0x1000));
  };
  for (uint64_t i = 0; i < 65; ++i) {
    append_load(i);
  }
  iree_hal_amd_gpu_profile_operation_complete(profile_, &operation,
                                              &operation.completion);
  std::barrier<> sink_entered(2);
  std::barrier<> producer_finished(2);
  std::thread producer([&] {
    sink_entered.arrive_and_wait();
    // Grow the backing while the sink still borrows its first output batch.
    for (uint64_t i = 65; i < 193; ++i) {
      append_load(i);
    }
    iree_hal_amd_gpu_profile_operation_complete(profile_, &operation,
                                                &operation.completion);
    producer_finished.arrive_and_wait();
  });
  sink_.during_write = [&] {
    sink_entered.arrive_and_wait();
    producer_finished.arrive_and_wait();
  };
  IREE_EXPECT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  producer.join();
  EXPECT_EQ(sink_.loads.size(), 67u);
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  ASSERT_EQ(sink_.loads.size(), 195u);
  EXPECT_EQ(sink_.images.size(), 1u);
  for (uint64_t i = 0; i < 193; ++i) {
    EXPECT_EQ(sink_.loads[i + 2].load_delta,
              0x300000000ull + i * 0x1000 - executable.image.virtual_base);
  }
  iree_hal_amd_gpu_profile_executable_release(metadata);
  iree_hal_executable_release(&executable.base);
}

TEST_F(GpuProfileTest, FailedLoadBatchRetriesWithoutRepeatingAcceptedRecords) {
  options_.data_families = IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_METADATA;
  ASSERT_NO_FATAL_FAILURE(Begin());
  ReflectionExecutable executable;
  iree_hal_amd_gpu_profile_executable_t* metadata = nullptr;
  IREE_ASSERT_OK(executable.Capture(&metadata));
  iree_hal_amd_gpu_profile_operation_t operation;
  iree_hal_amd_gpu_profile_operation_initialize(
      profile_, 0, IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_DISPATCH, 0, 1, 1,
      &operation);
  operation.dispatch = {metadata, iree_hal_profile_dispatch_event_default()};
  operation.completion.count = 1;
  iree_hal_amd_gpu_profile_operation_complete(profile_, &operation,
                                              &operation.completion);
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  for (uint64_t i = 0; i < 65; ++i) {
    IREE_ASSERT_OK(iree_hal_amd_gpu_profile_executable_add_load(
        metadata, executable.image.virtual_base, executable.image.byte_length,
        0x300000000ull + i * 0x1000));
  }
  iree_hal_amd_gpu_profile_operation_complete(profile_, &operation,
                                              &operation.completion);
  sink_.during_write = [&] {
    sink_.fail_content_type =
        IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLE_CODE_OBJECT_LOADS;
  };
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS,
                        iree_hal_amd_gpu_profile_flush(profile_));
  EXPECT_GT(sink_.loads.size(), 2u);
  EXPECT_LT(sink_.loads.size(), 67u);
  sink_.fail_content_type = {};
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  ASSERT_EQ(sink_.loads.size(), 67u);
  EXPECT_EQ(sink_.images.size(), 1u);
  for (uint64_t i = 0; i < 65; ++i) {
    EXPECT_EQ(sink_.loads[i + 2].load_delta,
              0x300000000ull + i * 0x1000 - executable.image.virtual_base);
  }
  iree_hal_amd_gpu_profile_executable_release(metadata);
  iree_hal_executable_release(&executable.base);
}

TEST_F(GpuProfileTest, PlacementAllocationDoesNotBlockFlushOrLoseHistory) {
  options_.data_families = IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_METADATA;
  ASSERT_NO_FATAL_FAILURE(Begin());
  auto& allocator = allocator_;
  ReflectionExecutable executable;
  iree_hal_amd_gpu_profile_executable_t* metadata = nullptr;
  IREE_ASSERT_OK(executable.Capture(allocator.allocator(), &metadata));
  iree_hal_amd_gpu_profile_operation_t operation;
  iree_hal_amd_gpu_profile_operation_initialize(
      profile_, 0, IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_DISPATCH, 0, 1, 1,
      &operation);
  operation.dispatch = {metadata, iree_hal_profile_dispatch_event_default()};
  operation.completion.count = 1;
  iree_hal_amd_gpu_profile_operation_complete(profile_, &operation,
                                              &operation.completion);
  allocator.before_allocate = [&] {
    IREE_EXPECT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  };
  allocator.fail = true;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        iree_hal_amd_gpu_profile_executable_add_load(
                            metadata, executable.image.virtual_base,
                            executable.image.byte_length, 0x300000000ull));
  EXPECT_EQ(sink_.loads.size(), 2u);
  allocator.fail = false;
  allocator.before_allocate = {};
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_executable_add_load(
      metadata, executable.image.virtual_base, executable.image.byte_length,
      0x300000000ull));
  iree_hal_amd_gpu_profile_operation_complete(profile_, &operation,
                                              &operation.completion);
  const uint32_t allocations = allocator.allocation_count;
  IREE_EXPECT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  EXPECT_EQ(allocator.allocation_count, allocations);
  ASSERT_EQ(sink_.loads.size(), 3u);
  EXPECT_EQ(sink_.loads.back().load_delta,
            0x300000000ull - executable.image.virtual_base);
  EXPECT_EQ(sink_.images.size(), 1u);
  iree_hal_amd_gpu_profile_executable_release(metadata);
  iree_hal_executable_release(&executable.base);
}

TEST_F(GpuProfileTest, DispatchDropsAndConcurrentFlushKeepOwnershipBounded) {
  options_.data_families = IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS;
  ASSERT_NO_FATAL_FAILURE(Begin(100000000));
  ReflectionExecutable executable;
  iree_hal_amd_gpu_profile_executable_t* metadata = nullptr;
  IREE_ASSERT_OK(executable.Capture(&metadata));
  iree_hal_executable_release(&executable.base);
  iree_hal_amd_gpu_profile_sample_t sample = {7, 9};
  iree_hal_amd_gpu_profile_operation_t operation;
  iree_hal_amd_gpu_profile_operation_initialize(
      profile_, 0, IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_DISPATCH, 0, 1, 1,
      &operation);
  operation.dispatch = {metadata, iree_hal_profile_dispatch_event_default()};
  operation.dispatch.event.executable_id =
      iree_hal_amd_gpu_profile_executable_id(metadata);
  operation.completion.samples = &sample;
  operation.completion.count = 1;
  operation.completion.sample_stride = sizeof(sample);
  for (size_t i = 0; i < 8193; ++i) {
    iree_hal_amd_gpu_profile_operation_complete(profile_, &operation,
                                                &operation.completion);
  }
  sink_.during_write = [&] {
    // This append sees the full snapshot still owned by the consumer. It is a
    // counted drop, not an overwrite or a mutex held across the sink callback.
    iree_hal_amd_gpu_profile_operation_complete(profile_, &operation,
                                                &operation.completion);
  };
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  EXPECT_EQ(sink_.dispatches.size() + sink_.dropped, 8194u);
  for (size_t i = 0; i < 19; ++i) {
    iree_hal_amd_gpu_profile_operation_complete(profile_, &operation,
                                                &operation.completion);
  }
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  EXPECT_EQ(sink_.dispatches.size() + sink_.dropped, 8213u);
  EXPECT_EQ(sink_.executables.size(), 1u);
  iree_hal_amd_gpu_profile_executable_release(metadata);
}

TEST_F(GpuProfileTest,
       ChunkRetirementCopiesOnlyItsRangeBeforeSamplesAreReused) {
  options_.data_families = IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS;
  ASSERT_NO_FATAL_FAILURE(Begin(100000000));
  ReflectionExecutable executable;
  iree_hal_amd_gpu_profile_executable_t* metadata = nullptr;
  IREE_ASSERT_OK(executable.Capture(&metadata));
  auto record = iree_hal_profile_command_buffer_record_default();
  record.command_buffer_id = 72;
  iree_hal_amd_gpu_profile_commands_t* commands = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_commands_create(
      &record, iree_allocator_system(), &commands));
  for (uint32_t i = 0; i < 5; ++i) {
    iree_hal_amd_gpu_profile_dispatch_t dispatch = {
        .executable = metadata,
        .event = iree_hal_profile_dispatch_event_default(),
    };
    dispatch.event.executable_id =
        iree_hal_amd_gpu_profile_executable_id(metadata);
    dispatch.event.command_buffer_id = record.command_buffer_id;
    dispatch.event.command_index = i * 2;
    IREE_ASSERT_OK(
        iree_hal_amd_gpu_profile_commands_append(commands, dispatch, {}));
  }
  iree_hal_amd_gpu_profile_executable_release(metadata);
  iree_hal_executable_release(&executable.base);
  iree_hal_amd_gpu_profile_operation_t operation;
  iree_hal_amd_gpu_profile_operation_initialize(
      profile_, 0, IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_EXECUTE, 0, 1, 5,
      &operation);
  operation.commands = commands;
  operation.completion.count = 5;
  // Native signal timestamp pairs may be interleaved with other device fields.
  // The producer reuses these bytes before the caller exports either chunk.
  struct NativeSample {
    // Native bookkeeping preceding the timestamp fields.
    uint64_t prefix[4];
    // Firmware-owned pair read only after native completion.
    iree_hal_amd_gpu_profile_sample_t sample;
    // Native bookkeeping following the timestamp fields.
    uint64_t suffix[2];
  } samples[3] = {};
  for (uint32_t first : {0u, 2u}) {
    const uint32_t count = first ? 3 : 2;
    for (uint32_t i = 0; i < count; ++i) {
      samples[i].sample = {(first + i) * 10 + 1, (first + i) * 10 + 7};
    }
    const iree_hal_amd_gpu_profile_completion_t completion = {
        .samples = &samples[0].sample,
        .sample_stride = sizeof(samples[0]),
        .first = first,
        .count = count,
    };
    iree_hal_amd_gpu_profile_operation_complete(profile_, &operation,
                                                &completion);
    std::memset(samples, 0, sizeof(samples));
  }
  iree_hal_amd_gpu_profile_commands_release(commands);
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  ASSERT_EQ(sink_.dispatches.size(), 5u);
  EXPECT_EQ(sink_.commands, std::vector<uint64_t>({72}));
  for (uint32_t i = 0; i < 5; ++i) {
    const auto& event = sink_.dispatches[i];
    EXPECT_EQ(event.submission_id, operation.event.submission_id);
    EXPECT_EQ(event.command_index, i * 2);
    EXPECT_EQ(event.start_tick, i * 10 + 1);
    EXPECT_EQ(event.end_tick, i * 10 + 7);
  }
}

TEST_F(GpuProfileTest, MetadataOnlyReportsIncompleteIdentityCoverage) {
  options_.data_families = IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_METADATA;
  ASSERT_NO_FATAL_FAILURE(Begin());
  ReflectionExecutable executable;
  executable.names[1].clear();
  iree_hal_amd_gpu_profile_executable_t* metadata = nullptr;
  IREE_ASSERT_OK(executable.Capture(&metadata));
  iree_hal_executable_release(&executable.base);
  iree_hal_amd_gpu_profile_operation_t operation;
  iree_hal_amd_gpu_profile_operation_initialize(
      profile_, 0, IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_DISPATCH, 0, 1, 1,
      &operation);
  operation.dispatch = {metadata, iree_hal_profile_dispatch_event_default()};
  operation.dispatch.event.executable_id =
      iree_hal_amd_gpu_profile_executable_id(metadata);
  operation.completion.count = 1;
  for (size_t i = 0; i < 4097; ++i) {
    iree_hal_amd_gpu_profile_operation_complete(profile_, &operation,
                                                &operation.completion);
  }
  iree_hal_amd_gpu_profile_executable_release(metadata);
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  EXPECT_EQ(sink_.incomplete_metadata, 1u);
  EXPECT_EQ(sink_.executables.size(), 1u);
  EXPECT_EQ(sink_.functions, std::vector<std::string>({"first", ""}));
  EXPECT_TRUE(sink_.dispatches.empty());
}

TEST_F(GpuProfileTest, LiveRetirementAndFlushPreserveSamplesAcrossRingWraps) {
  options_.data_families = IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS;
  ASSERT_NO_FATAL_FAILURE(Begin(100000000));
  ReflectionExecutable executable;
  iree_hal_amd_gpu_profile_executable_t* metadata = nullptr;
  IREE_ASSERT_OK(executable.Capture(&metadata));
  iree_hal_executable_release(&executable.base);
  const uint64_t executable_id =
      iree_hal_amd_gpu_profile_executable_id(metadata);
  std::atomic<bool> finished = false;
  std::thread retirement([&] {
    for (uint32_t i = 0; i < 10000; ++i) {
      iree_hal_amd_gpu_profile_operation_t operation;
      iree_hal_amd_gpu_profile_operation_initialize(
          profile_, 0, IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_DISPATCH, 0, 1, 1,
          &operation);
      operation.dispatch = {metadata,
                            iree_hal_profile_dispatch_event_default()};
      operation.dispatch.event.executable_id = executable_id;
      const iree_hal_amd_gpu_profile_sample_t sample = {
          operation.event.submission_id * 10,
          operation.event.submission_id * 10 + 5};
      operation.completion.samples = &sample;
      operation.completion.count = 1;
      operation.completion.sample_stride = sizeof(sample);
      iree_hal_amd_gpu_profile_operation_complete(profile_, &operation,
                                                  &operation.completion);
    }
    finished.store(true, std::memory_order_release);
  });
  while (!finished.load(std::memory_order_acquire)) {
    IREE_EXPECT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  }
  retirement.join();
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_flush(profile_));
  EXPECT_EQ(sink_.dispatches.size() + sink_.dropped, 10000u);
  for (const auto& event : sink_.dispatches) {
    EXPECT_EQ(event.start_tick, event.submission_id * 10);
    EXPECT_EQ(event.end_tick, event.submission_id * 10 + 5);
  }
  EXPECT_EQ(sink_.executables.size(), 1u);
  iree_hal_amd_gpu_profile_executable_release(metadata);
}

}  // namespace
