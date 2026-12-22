// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tooling/profile/att/bundle.h"

#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

static iree_hal_profile_file_record_t MakeChunk(
    iree_string_view_t content_type, const std::vector<uint8_t>& payload) {
  iree_hal_profile_file_record_t chunk;
  memset(&chunk, 0, sizeof(chunk));
  chunk.header.record_type = IREE_HAL_PROFILE_FILE_RECORD_TYPE_CHUNK;
  chunk.content_type = content_type;
  chunk.payload = iree_make_const_byte_span(payload.data(), payload.size());
  return chunk;
}

static iree_status_t ParseChunk(iree_profile_att_profile_t* profile,
                                iree_string_view_t content_type,
                                const std::vector<uint8_t>& payload,
                                iree_hal_profile_session_id_t session_id =
                                    IREE_HAL_PROFILE_SESSION_ID_NONE) {
  iree_hal_profile_file_record_t chunk = MakeChunk(content_type, payload);
  chunk.header.session_id = session_id;
  return iree_profile_att_profile_parse_record(profile, &chunk);
}

template <typename T>
static void AppendRecord(std::vector<uint8_t>* payload, const T& record,
                         std::initializer_list<uint8_t> inline_payload = {}) {
  const iree_host_size_t offset = payload->size();
  payload->resize(offset + record.record_length);
  memcpy(payload->data() + offset, &record, sizeof(record));
  if (inline_payload.size() > 0) {
    memcpy(payload->data() + offset + sizeof(record), inline_payload.begin(),
           inline_payload.size());
  }
}

static void AppendTraceRecord(std::vector<uint8_t>* payload,
                              iree_hal_profile_executable_trace_record_t record,
                              std::initializer_list<uint8_t> trace_payload) {
  const iree_host_size_t offset = payload->size();
  payload->resize(offset + sizeof(record) + trace_payload.size());
  memcpy(payload->data() + offset, &record, sizeof(record));
  memcpy(payload->data() + offset + sizeof(record), trace_payload.begin(),
         trace_payload.size());
}

TEST(AttBundleTest, ParsesIndexesAndFindsRelationships) {
  iree_profile_att_profile_t profile;
  iree_profile_att_profile_initialize(iree_allocator_system(), &profile);

  std::vector<uint8_t> code_object_payload;
  iree_hal_profile_executable_code_object_record_t code_object =
      iree_hal_profile_executable_code_object_record_default();
  code_object.record_length = sizeof(code_object) + 3;
  code_object.executable_id = 10;
  code_object.code_object_id = 20;
  code_object.data_length = 3;
  AppendRecord(&code_object_payload, code_object, {0xAA, 0xBB, 0xCC});
  IREE_ASSERT_OK(ParseChunk(
      &profile, IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLE_CODE_OBJECTS,
      code_object_payload));

  std::vector<uint8_t> load_payload;
  iree_hal_profile_executable_code_object_load_record_t load =
      iree_hal_profile_executable_code_object_load_record_default();
  load.physical_device_ordinal = 2;
  load.executable_id = 10;
  load.code_object_id = 20;
  load.load_delta = 4096;
  load.load_size = 65536;
  AppendRecord(&load_payload, load);
  IREE_ASSERT_OK(ParseChunk(
      &profile, IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLE_CODE_OBJECT_LOADS,
      load_payload));

  std::vector<uint8_t> function_payload;
  iree_hal_profile_executable_function_record_t function_record =
      iree_hal_profile_executable_function_record_default();
  function_record.record_length = sizeof(function_record) + 11;
  function_record.executable_id = 10;
  function_record.function_ordinal = 3;
  function_record.name_length = 11;
  AppendRecord(&function_payload, function_record,
               {'d', 'i', 's', 'p', 'a', 't', 'c', 'h', '_', 'f', 'n'});
  IREE_ASSERT_OK(ParseChunk(&profile,
                            IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLE_FUNCTIONS,
                            function_payload));

  std::vector<uint8_t> dispatch_payload;
  iree_hal_profile_dispatch_event_t dispatch =
      iree_hal_profile_dispatch_event_default();
  dispatch.event_id = 7;
  dispatch.submission_id = 8;
  dispatch.command_buffer_id = 9;
  dispatch.command_index = 4;
  dispatch.executable_id = 10;
  dispatch.function_ordinal = 3;
  AppendRecord(&dispatch_payload, dispatch);
  iree_hal_profile_file_record_t dispatch_chunk = MakeChunk(
      IREE_HAL_PROFILE_CONTENT_TYPE_DISPATCH_EVENTS, dispatch_payload);
  dispatch_chunk.header.physical_device_ordinal = 2;
  dispatch_chunk.header.queue_ordinal = 5;
  IREE_ASSERT_OK(
      iree_profile_att_profile_parse_record(&profile, &dispatch_chunk));

  std::vector<uint8_t> trace_payload;
  iree_hal_profile_executable_trace_record_t trace =
      iree_hal_profile_executable_trace_record_default();
  trace.record_length = sizeof(trace);
  trace.format = IREE_HAL_PROFILE_EXECUTABLE_TRACE_FORMAT_AMDGPU_ATT;
  trace.trace_id = 11;
  trace.dispatch_event_id = 7;
  trace.submission_id = 8;
  trace.command_buffer_id = 9;
  trace.command_index = 4;
  trace.executable_id = 10;
  trace.function_ordinal = 3;
  trace.physical_device_ordinal = 2;
  trace.queue_ordinal = 5;
  trace.data_length = 4;
  AppendTraceRecord(&trace_payload, trace, {0x01, 0x02, 0x03, 0x04});
  IREE_ASSERT_OK(ParseChunk(&profile,
                            IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLE_TRACES,
                            trace_payload));

  ASSERT_EQ(1u, profile.code_object_count);
  ASSERT_EQ(1u, profile.code_object_load_count);
  ASSERT_EQ(1u, profile.function_count);
  ASSERT_EQ(1u, profile.dispatch_count);
  ASSERT_EQ(1u, profile.trace_count);

  const iree_profile_att_code_object_t* found_code_object =
      iree_profile_att_profile_find_code_object(
          &profile, IREE_HAL_PROFILE_SESSION_ID_NONE, 10, 20);
  ASSERT_NE(nullptr, found_code_object);
  ASSERT_EQ(3u, found_code_object->data.data_length);
  EXPECT_EQ(0xBB, found_code_object->data.data[1]);

  const iree_profile_att_function_t* found_function =
      iree_profile_att_profile_find_function(
          &profile, IREE_HAL_PROFILE_SESSION_ID_NONE, 10, 3);
  ASSERT_NE(nullptr, found_function);
  EXPECT_TRUE(
      iree_string_view_equal(found_function->name, IREE_SV("dispatch_fn")));

  const iree_profile_att_dispatch_t* found_dispatch =
      iree_profile_att_profile_find_dispatch(&profile, &profile.traces[0]);
  ASSERT_NE(nullptr, found_dispatch);
  EXPECT_EQ(2u, found_dispatch->physical_device_ordinal);
  EXPECT_EQ(5u, found_dispatch->queue_ordinal);

  iree_profile_att_profile_deinitialize(&profile);
}

TEST(AttBundleTest, KeepsSessionLocalRelationshipsDistinct) {
  iree_profile_att_profile_t profile;
  iree_profile_att_profile_initialize(iree_allocator_system(), &profile);

  const iree_hal_profile_session_id_t session_ids[] = {11, 22};
  std::vector<uint8_t> code_object_payloads[IREE_ARRAYSIZE(session_ids)];
  std::vector<uint8_t> dispatch_payloads[IREE_ARRAYSIZE(session_ids)];
  std::vector<uint8_t> trace_payloads[IREE_ARRAYSIZE(session_ids)];
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(session_ids); ++i) {
    const iree_hal_profile_session_id_t session_id = session_ids[i];
    iree_hal_profile_executable_code_object_record_t code_object =
        iree_hal_profile_executable_code_object_record_default();
    code_object.record_length = sizeof(code_object) + 1;
    code_object.executable_id = 10;
    code_object.code_object_id = 20;
    code_object.data_length = 1;
    AppendRecord(&code_object_payloads[i], code_object,
                 {session_id == 11 ? uint8_t{0xAA} : uint8_t{0xBB}});
    IREE_ASSERT_OK(ParseChunk(
        &profile, IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLE_CODE_OBJECTS,
        code_object_payloads[i], session_id));

    iree_hal_profile_dispatch_event_t dispatch =
        iree_hal_profile_dispatch_event_default();
    dispatch.event_id = 7;
    dispatch.submission_id = 8;
    dispatch.command_buffer_id = 9;
    dispatch.command_index = 4;
    dispatch.executable_id = 10;
    dispatch.function_ordinal = 3;
    AppendRecord(&dispatch_payloads[i], dispatch);
    iree_hal_profile_file_record_t dispatch_chunk = MakeChunk(
        IREE_HAL_PROFILE_CONTENT_TYPE_DISPATCH_EVENTS, dispatch_payloads[i]);
    dispatch_chunk.header.session_id = session_id;
    dispatch_chunk.header.physical_device_ordinal = 2;
    dispatch_chunk.header.queue_ordinal = session_id == 11 ? 1 : 2;
    IREE_ASSERT_OK(
        iree_profile_att_profile_parse_record(&profile, &dispatch_chunk));

    iree_hal_profile_executable_trace_record_t trace =
        iree_hal_profile_executable_trace_record_default();
    trace.record_length = sizeof(trace);
    trace.format = IREE_HAL_PROFILE_EXECUTABLE_TRACE_FORMAT_AMDGPU_ATT;
    trace.trace_id = 30;
    trace.dispatch_event_id = 7;
    trace.submission_id = 8;
    trace.command_buffer_id = 9;
    trace.command_index = 4;
    trace.executable_id = 10;
    trace.function_ordinal = 3;
    trace.physical_device_ordinal = 2;
    trace.queue_ordinal = session_id == 11 ? 1 : 2;
    trace.data_length = 1;
    AppendTraceRecord(&trace_payloads[i], trace, {0x01});
    IREE_ASSERT_OK(ParseChunk(&profile,
                              IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLE_TRACES,
                              trace_payloads[i], session_id));
  }

  const iree_profile_att_code_object_t* first_code_object =
      iree_profile_att_profile_find_code_object(&profile, 11, 10, 20);
  const iree_profile_att_code_object_t* second_code_object =
      iree_profile_att_profile_find_code_object(&profile, 22, 10, 20);
  ASSERT_NE(first_code_object, nullptr);
  ASSERT_NE(second_code_object, nullptr);
  EXPECT_EQ(first_code_object->data.data[0], 0xAA);
  EXPECT_EQ(second_code_object->data.data[0], 0xBB);

  ASSERT_EQ(profile.trace_count, 2u);
  const iree_profile_att_dispatch_t* first_dispatch =
      iree_profile_att_profile_find_dispatch(&profile, &profile.traces[0]);
  const iree_profile_att_dispatch_t* second_dispatch =
      iree_profile_att_profile_find_dispatch(&profile, &profile.traces[1]);
  ASSERT_NE(first_dispatch, nullptr);
  ASSERT_NE(second_dispatch, nullptr);
  EXPECT_EQ(first_dispatch->session_id, 11u);
  EXPECT_EQ(first_dispatch->queue_ordinal, 1u);
  EXPECT_EQ(second_dispatch->session_id, 22u);
  EXPECT_EQ(second_dispatch->queue_ordinal, 2u);

  iree_profile_att_profile_deinitialize(&profile);
}

// A trace of a whole command buffer covers the functions its execution
// dispatched, not those of other executions.
TEST(AttBundleTest, CommandBufferTraceCoversItsDispatches) {
  iree_profile_att_profile_t profile;
  iree_profile_att_profile_initialize(iree_allocator_system(), &profile);

  std::vector<uint8_t> function_payload;
  for (const uint8_t name : {'a', 'b', 'c'}) {
    iree_hal_profile_executable_function_record_t function =
        iree_hal_profile_executable_function_record_default();
    function.record_length = sizeof(function) + 1;
    function.executable_id = 10;
    function.function_ordinal = name - 'a';
    function.name_length = 1;
    AppendRecord(&function_payload, function, {name});
  }
  IREE_ASSERT_OK(ParseChunk(&profile,
                            IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLE_FUNCTIONS,
                            function_payload));

  // Submission 8 dispatches a and b. Submission 9 dispatches c.
  std::vector<uint8_t> dispatch_payload;
  for (uint32_t i = 0; i < 3; ++i) {
    iree_hal_profile_dispatch_event_t dispatch =
        iree_hal_profile_dispatch_event_default();
    dispatch.event_id = 1 + i;
    dispatch.submission_id = i < 2 ? 8 : 9;
    dispatch.command_buffer_id = 7;
    dispatch.command_index = i;
    dispatch.executable_id = 10;
    dispatch.function_ordinal = i;
    AppendRecord(&dispatch_payload, dispatch);
  }
  iree_hal_profile_file_record_t dispatch_chunk = MakeChunk(
      IREE_HAL_PROFILE_CONTENT_TYPE_DISPATCH_EVENTS, dispatch_payload);
  dispatch_chunk.header.physical_device_ordinal = 0;
  dispatch_chunk.header.queue_ordinal = 5;
  IREE_ASSERT_OK(
      iree_profile_att_profile_parse_record(&profile, &dispatch_chunk));

  iree_profile_att_trace_t trace = {};
  trace.record = iree_hal_profile_executable_trace_record_default();
  trace.record.submission_id = 8;
  trace.record.command_buffer_id = 7;
  trace.record.physical_device_ordinal = 0;
  trace.record.queue_ordinal = 5;
  EXPECT_TRUE(iree_profile_att_trace_covers_command_buffer(&trace));
  EXPECT_TRUE(iree_profile_att_profile_trace_covers_function(&profile, &trace,
                                                             IREE_SV("a")));
  EXPECT_TRUE(iree_profile_att_profile_trace_covers_function(&profile, &trace,
                                                             IREE_SV("b")));
  EXPECT_FALSE(iree_profile_att_profile_trace_covers_function(&profile, &trace,
                                                              IREE_SV("c")));

  // A trace of one command covers only its own function.
  trace.record.command_index = 1;
  trace.record.executable_id = 10;
  trace.record.function_ordinal = 1;
  EXPECT_FALSE(iree_profile_att_trace_covers_command_buffer(&trace));
  EXPECT_FALSE(iree_profile_att_profile_trace_covers_function(&profile, &trace,
                                                              IREE_SV("a")));
  EXPECT_TRUE(iree_profile_att_profile_trace_covers_function(&profile, &trace,
                                                             IREE_SV("b")));

  iree_profile_att_profile_deinitialize(&profile);
}

// Traces without code-object markers report raw addresses, which only the loads
// of their own session and device can translate.
TEST(AttBundleTest, ResolvesRawAddressesThroughLoads) {
  iree_profile_att_profile_t profile;
  iree_profile_att_profile_initialize(iree_allocator_system(), &profile);

  std::vector<uint8_t> payload;
  const auto append_load = [&](uint32_t device, uint64_t code_object_id,
                               int64_t load_delta) {
    iree_hal_profile_executable_code_object_load_record_t load =
        iree_hal_profile_executable_code_object_load_record_default();
    load.physical_device_ordinal = device;
    load.executable_id = code_object_id;
    load.code_object_id = code_object_id;
    load.load_delta = load_delta;
    load.load_size = 0x2000;
    AppendRecord(&payload, load);
  };
  append_load(0, 1, 0x10000);
  append_load(0, 1, 0x20000);
  append_load(0, 2, 0x30000);
  append_load(1, 3, 0x40000);
  // Two code objects used the same address during the session.
  append_load(0, 4, 0x50000);
  append_load(0, 5, 0x51000);
  IREE_ASSERT_OK(ParseChunk(
      &profile, IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLE_CODE_OBJECT_LOADS,
      payload));

  iree_profile_att_trace_t trace = {};
  trace.record = iree_hal_profile_executable_trace_record_default();
  trace.record.physical_device_ordinal = 0;
  uint64_t code_object_id = 0;
  uint64_t virtual_address = 0;
  const auto resolve = [&](uint64_t address) {
    return iree_profile_att_profile_resolve_address(
        &profile, &trace, address, &code_object_id, &virtual_address);
  };

  // Both placements of one code object translate to the same instruction.
  for (const uint64_t load_delta : {0x10000, 0x20000}) {
    ASSERT_TRUE(resolve(load_delta + 0x1008));
    EXPECT_EQ(code_object_id, 1u);
    EXPECT_EQ(virtual_address, 0x1008u);
  }
  ASSERT_TRUE(resolve(0x31FFF));
  EXPECT_EQ(code_object_id, 2u);
  EXPECT_EQ(virtual_address, 0x1FFFu);

  EXPECT_FALSE(resolve(0x32000));
  EXPECT_FALSE(resolve(0x0FFFF));
  EXPECT_FALSE(resolve(0x41000));
  EXPECT_TRUE(resolve(0x50FFF));
  EXPECT_FALSE(resolve(0x51000));

  trace.record.physical_device_ordinal = 1;
  EXPECT_TRUE(resolve(0x41000));
  trace.session_id = profile.code_object_loads[0].session_id + 1;
  EXPECT_FALSE(resolve(0x41000));

  iree_profile_att_profile_deinitialize(&profile);
}

TEST(AttBundleTest, RejectsMalformedCodeObjectLength) {
  iree_profile_att_profile_t profile;
  iree_profile_att_profile_initialize(iree_allocator_system(), &profile);

  std::vector<uint8_t> payload;
  iree_hal_profile_executable_code_object_record_t code_object =
      iree_hal_profile_executable_code_object_record_default();
  code_object.record_length = sizeof(code_object) + 2;
  code_object.data_length = 3;
  AppendRecord(&payload, code_object, {0xAA, 0xBB});

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_DATA_LOSS,
      ParseChunk(&profile,
                 IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLE_CODE_OBJECTS,
                 payload));

  iree_profile_att_profile_deinitialize(&profile);
}

}  // namespace
