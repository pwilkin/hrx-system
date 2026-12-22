// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tooling/device_profiling.h"

#include <cstring>
#include <initializer_list>
#include <list>
#include <string>
#include <vector>

#include "iree/async/frontier_tracker.h"
#include "iree/base/tooling/flags.h"
#include "iree/hal/testing/mock_device.h"
#include "iree/hal/utils/profile_file.h"
#include "iree/io/file_contents.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/testing/temp_file.h"

namespace iree::tooling {
namespace {

// One finished session read back from a profile.
struct Session {
  // Identity shared by all records of the session.
  iree_hal_profile_session_id_t id = IREE_HAL_PROFILE_SESSION_ID_NONE;
  // Whether the session's end record was read.
  bool ended = false;
  // Families the session's device did without.
  std::vector<iree_hal_profile_collection_record_t> omissions;
};

// Parses |flags|. String flags keep pointing into the parsed arguments, so
// those of every call stay alive until the process exits.
iree_status_t ParseFlags(std::initializer_list<std::string> flags) {
  static std::list<std::vector<std::string>> retained_arguments;
  retained_arguments.push_back({"device_profiling_test"});
  std::vector<std::string>& arguments = retained_arguments.back();
  arguments.insert(arguments.end(), flags);
  std::vector<char*> args;
  for (std::string& argument : arguments) {
    args.push_back(argument.data());
  }
  args.push_back(nullptr);
  int argc = static_cast<int>(arguments.size());
  char** argv = args.data();
  return iree_flags_parse(IREE_FLAGS_PARSE_MODE_DEFAULT, &argc, &argv);
}

// Creates a group with one mock device per entry of |families|, the data
// families that device can record.
iree_hal_device_group_t* CreateDeviceGroup(
    std::initializer_list<iree_hal_device_profiling_data_families_t> families) {
  iree_async_frontier_tracker_t* frontier_tracker = nullptr;
  IREE_CHECK_OK(iree_async_frontier_tracker_create(
      iree_async_frontier_tracker_options_default(), iree_allocator_system(),
      &frontier_tracker));
  iree_hal_device_group_builder_t builder;
  iree_hal_device_group_builder_initialize(&builder, frontier_tracker);
  iree_async_frontier_tracker_release(frontier_tracker);
  // The builder borrows its devices until it is finalized.
  std::vector<iree_hal_device_t*> devices;
  for (iree_hal_device_profiling_data_families_t device_families : families) {
    iree_hal_mock_device_options_t options;
    iree_hal_mock_device_options_initialize(&options);
    options.identifier = IREE_SV("mock");
    options.profiling_data_families = device_families;
    iree_hal_device_t* device = nullptr;
    IREE_CHECK_OK(iree_hal_mock_device_create(&options, iree_allocator_system(),
                                              &device));
    IREE_CHECK_OK(iree_hal_device_group_builder_add_device(&builder, device));
    devices.push_back(device);
  }
  iree_hal_device_group_t* group = nullptr;
  IREE_CHECK_OK(iree_hal_device_group_builder_finalize(
      &builder, iree_allocator_system(), &group));
  for (iree_hal_device_t* device : devices) {
    iree_hal_device_release(device);
  }
  return group;
}

std::vector<Session> ReadSessions(iree_string_view_t path) {
  std::vector<Session> sessions;
  iree_io_file_contents_t* contents = nullptr;
  IREE_CHECK_OK(
      iree_io_file_contents_read(path, iree_allocator_system(), &contents));
  iree_hal_profile_file_header_t header;
  iree_host_size_t offset = 0;
  IREE_CHECK_OK(iree_hal_profile_file_parse_header(contents->const_buffer,
                                                   &header, &offset));
  const iree_const_byte_span_t bundle = iree_make_const_byte_span(
      contents->const_buffer.data,
      static_cast<iree_host_size_t>(header.file_length));
  while (offset < bundle.data_length) {
    iree_hal_profile_file_record_t record;
    IREE_CHECK_OK(
        iree_hal_profile_file_parse_record(bundle, offset, &record, &offset));
    if (record.header.record_type ==
        IREE_HAL_PROFILE_FILE_RECORD_TYPE_SESSION_BEGIN) {
      sessions.emplace_back();
      sessions.back().id = record.header.session_id;
      continue;
    }
    for (Session& session : sessions) {
      if (session.id != record.header.session_id) {
        continue;
      }
      if (record.header.record_type ==
          IREE_HAL_PROFILE_FILE_RECORD_TYPE_SESSION_END) {
        session.ended = true;
      } else if (iree_string_view_equal(
                     record.content_type,
                     IREE_HAL_PROFILE_CONTENT_TYPE_COLLECTIONS)) {
        iree_hal_profile_collection_record_t omission;
        memcpy(&omission, record.payload.data, sizeof(omission));
        EXPECT_EQ(IREE_HAL_PROFILE_COLLECTION_STATE_OMITTED, omission.state);
        EXPECT_EQ(static_cast<uint32_t>(IREE_STATUS_UNIMPLEMENTED),
                  omission.status_code);
        // The device's own words for the rejection follow the record.
        const std::string message(
            reinterpret_cast<const char*>(record.payload.data) +
                sizeof(omission),
            record.payload.data_length - sizeof(omission));
        EXPECT_EQ(omission.message_length, message.size());
        EXPECT_NE(std::string::npos, message.find("mock device")) << message;
        session.omissions.push_back(omission);
      }
    }
  }
  iree_io_file_contents_free(contents);
  return sessions;
}

constexpr iree_hal_device_profiling_data_families_t kQueueEvents =
    IREE_HAL_DEVICE_PROFILING_DATA_QUEUE_EVENTS;
constexpr iree_hal_device_profiling_data_families_t kDispatchEvents =
    IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS;
constexpr iree_hal_device_profiling_data_families_t kMemoryEvents =
    IREE_HAL_DEVICE_PROFILING_DATA_MEMORY_EVENTS;

TEST(DeviceProfilingTest, RejectedFamilyFailsByDefault) {
  testing::TempFilePath path("device_profiling", ".ireeprof");
  IREE_ASSERT_OK(ParseFlags({"--device_profiling_mode=queue-events",
                             "--device_profiling_output=" + path.path(),
                             "--device_profiling_allow_partial=false"}));
  iree_hal_device_group_t* group =
      CreateDeviceGroup({kQueueEvents, kDispatchEvents});
  iree_hal_profiling_from_flags_t* profiling = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED,
                        iree_hal_begin_device_group_profiling_from_flags(
                            group, iree_allocator_system(), &profiling));
  EXPECT_EQ(nullptr, profiling);
  iree_hal_device_group_release(group);
}

TEST(DeviceProfilingTest, PartialSessionRecordsWhatEachDeviceOmits) {
  testing::TempFilePath path("device_profiling", ".ireeprof");
  IREE_ASSERT_OK(ParseFlags(
      {"--device_profiling_mode=queue-events, dispatch-events,memory-events",
       "--device_profiling_output=" + path.path(),
       "--device_profiling_allow_partial"}));
  iree_hal_device_group_t* group = CreateDeviceGroup({
      kQueueEvents | kDispatchEvents | kMemoryEvents,
      kQueueEvents | kMemoryEvents,
      kDispatchEvents,
      IREE_HAL_DEVICE_PROFILING_DATA_NONE,
  });
  iree_hal_profiling_from_flags_t* profiling = nullptr;
  IREE_ASSERT_OK(iree_hal_begin_device_group_profiling_from_flags(
      group, iree_allocator_system(), &profiling));
  IREE_EXPECT_OK(iree_hal_end_profiling_from_flags(profiling));
  iree_hal_device_group_release(group);

  const std::vector<iree_hal_device_profiling_data_families_t> expected[] = {
      {},
      {kDispatchEvents},
      {kQueueEvents, kMemoryEvents},
      {kQueueEvents, kDispatchEvents, kMemoryEvents},
  };
  const std::vector<Session> sessions = ReadSessions(path.path_view());
  ASSERT_EQ(IREE_ARRAYSIZE(expected), sessions.size());
  for (size_t i = 0; i < sessions.size(); ++i) {
    SCOPED_TRACE(i);
    EXPECT_TRUE(sessions[i].ended);
    std::vector<iree_hal_device_profiling_data_families_t> omitted;
    for (const auto& omission : sessions[i].omissions) {
      omitted.push_back(omission.data_family);
    }
    EXPECT_EQ(expected[i], omitted);
  }
}

TEST(DeviceProfilingTest, UnknownFamilyIsRejected) {
  for (const char* mode :
       {"unknown", "queue-events,,memory-events", "queues"}) {
    SCOPED_TRACE(mode);
    IREE_ASSERT_OK(
        ParseFlags({std::string("--device_profiling_mode=") + mode}));
    bool required = false;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        iree_hal_profiling_from_flags_requires_retained_command_buffer_metadata(
            &required));
  }
}

TEST(DeviceProfilingTest, SampleLimitRequiresCounterSamples) {
  testing::TempFilePath path("device_profiling", ".ireeprof");
  iree_hal_device_group_t* group = CreateDeviceGroup({kQueueEvents});
  for (const char* limit : {"5", "-1"}) {
    SCOPED_TRACE(limit);
    IREE_ASSERT_OK(ParseFlags(
        {"--device_profiling_mode=queue-events",
         "--device_profiling_output=" + path.path(),
         std::string("--device_profiling_counter_max_samples=") + limit}));
    iree_hal_profiling_from_flags_t* profiling = nullptr;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          iree_hal_begin_device_group_profiling_from_flags(
                              group, iree_allocator_system(), &profiling));
    EXPECT_EQ(nullptr, profiling);
  }
  IREE_ASSERT_OK(ParseFlags({"--device_profiling_counter_max_samples=0"}));
  iree_hal_device_group_release(group);
}

TEST(DeviceProfilingTest, InvalidTraceOptionsAreRejected) {
  testing::TempFilePath path("device_profiling", ".ireeprof");
  iree_hal_device_group_t* group = CreateDeviceGroup({kQueueEvents});
  const std::initializer_list<std::string> cases[] = {
      // Options of a family the session does not collect.
      {"--device_profiling_mode=queue-events",
       "--device_profiling_trace_max_traces=2"},
      {"--device_profiling_mode=queue-events",
       "--device_profiling_trace_buffer_size=4096"},
      {"--device_profiling_mode=executable-traces",
       "--device_profiling_trace_max_traces=-1"},
      {"--device_profiling_mode=executable-traces",
       "--device_profiling_trace_buffer_size=-1"},
  };
  for (const auto& flags : cases) {
    SCOPED_TRACE(*(flags.begin() + 1));
    IREE_ASSERT_OK(ParseFlags({"--device_profiling_trace_max_traces=0",
                               "--device_profiling_trace_buffer_size=0",
                               "--device_profiling_output=" + path.path()}));
    IREE_ASSERT_OK(ParseFlags(flags));
    iree_hal_profiling_from_flags_t* profiling = nullptr;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          iree_hal_begin_device_group_profiling_from_flags(
                              group, iree_allocator_system(), &profiling));
    EXPECT_EQ(nullptr, profiling);
  }
  IREE_ASSERT_OK(ParseFlags({"--device_profiling_trace_max_traces=0",
                             "--device_profiling_trace_buffer_size=0"}));
  iree_hal_device_group_release(group);
}

}  // namespace
}  // namespace iree::tooling
