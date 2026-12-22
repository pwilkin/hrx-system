// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/utils/trace_profile.h"

#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace iree::hal {
namespace {

// Bytes of trace storage in each partition of the fake device.
constexpr uint32_t kPartitionCapacity = 16;
// Shader engines of the fake device. Ordinals are not dense.
constexpr uint32_t kOrdinals[] = {1, 4};

// What one partition of a fake result holds, followed by its trace bytes.
struct PartitionHeader {
  uint32_t complete;
  iree_hal_capture_trace_partition_flags_t flags;
  uint32_t length;
  uint32_t dropped_count;
};

// Result written by the fake device.
struct FakeResult {
  uint64_t contended;
  struct {
    PartitionHeader header;
    char bytes[kPartitionCapacity];
  } partitions[IREE_ARRAYSIZE(kOrdinals)];
};

struct FakeDevice {
  // HAL base object.
  iree_hal_resource_t resource;
  // Only family.
  iree_hal_queue_family_t family;
  // Specification of |family|.
  iree_hal_queue_family_spec_t family_spec;
  // Encoding named by new sets.
  iree_string_view_t format = IREE_SV("amdgpu_att");
  // Verification reported by new sets.
  bool is_verified = true;
  // Result of creating a set with stable clocks.
  iree_status_code_t clock_status = IREE_STATUS_OK;
  // Parameters of the last accepted set.
  iree_device_size_t partition_length = 0;
  std::vector<std::pair<std::string, std::string>> selections;
  // Live sets that hold the clocks.
  int clock_holder_count = 0;
  // Live sets.
  int set_count = 0;
};

struct FakeSet {
  // HAL base object.
  iree_hal_capture_set_t base;
  // Owner outliving the set.
  FakeDevice* device;
};

void DestroySet(iree_hal_capture_set_t* base_set) {
  FakeSet* set = reinterpret_cast<FakeSet*>(base_set);
  --set->device->set_count;
  if (base_set->info.flags & IREE_HAL_CAPTURE_SET_FLAG_STABLE_CLOCKS) {
    --set->device->clock_holder_count;
  }
  delete set;
}

iree_status_t DecodeTrace(const iree_hal_capture_set_t* set,
                          iree_const_byte_span_t result,
                          iree_hal_capture_trace_partition_t* out_partitions,
                          iree_hal_capture_result_flags_t* out_flags) {
  const FakeResult* fake = reinterpret_cast<const FakeResult*>(result.data);
  for (size_t i = 0; i < IREE_ARRAYSIZE(kOrdinals); ++i) {
    const PartitionHeader& header = fake->partitions[i].header;
    if (!header.complete) {
      return iree_make_status(IREE_STATUS_DATA_LOSS, "no result");
    }
    out_partitions[i] = {};
    out_partitions[i].ordinal = kOrdinals[i];
    out_partitions[i].flags = header.flags;
    out_partitions[i].offset =
        reinterpret_cast<const uint8_t*>(fake->partitions[i].bytes) -
        result.data;
    out_partitions[i].length = header.length;
    out_partitions[i].dropped_count = header.dropped_count;
  }
  *out_flags = fake->contended ? IREE_HAL_CAPTURE_RESULT_FLAG_CONTENDED
                               : IREE_HAL_CAPTURE_RESULT_FLAG_NONE;
  return iree_ok_status();
}

const iree_hal_capture_set_vtable_t* SetVTable() {
  static const iree_hal_capture_set_vtable_t vtable = {
      /*.destroy=*/DestroySet,
      /*.decode=*/nullptr,
      /*.decode_trace=*/DecodeTrace,
  };
  return &vtable;
}

iree_status_t CreateSet(iree_hal_device_t* base_device,
                        const iree_hal_queue_family_t* queue_family,
                        const iree_hal_capture_set_params_t* params,
                        iree_hal_capture_set_t** out_capture_set) {
  FakeDevice* device = reinterpret_cast<FakeDevice*>(base_device);
  if (params->kind != IREE_HAL_CAPTURE_KIND_EXECUTION_TRACE) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED, "traces only");
  }
  std::vector<std::pair<std::string, std::string>> selections;
  for (iree_host_size_t i = 0; i < params->trace.selections.count; ++i) {
    const iree_string_pair_t& pair = params->trace.selections.pairs[i];
    selections.emplace_back(std::string(pair.key.data, pair.key.size),
                            std::string(pair.value.data, pair.value.size));
    if (selections.back().first != "lane") {
      return iree_make_status(IREE_STATUS_NOT_FOUND, "unknown selection");
    }
  }
  const bool holds_clocks =
      (params->flags & IREE_HAL_CAPTURE_SET_FLAG_STABLE_CLOCKS) != 0;
  if (holds_clocks && device->clock_status != IREE_STATUS_OK) {
    return iree_make_status(device->clock_status, "clocks in use");
  }
  auto set = std::make_unique<FakeSet>();
  set->device = device;
  iree_hal_capture_set_info_t info = {};
  info.kind = params->kind;
  info.flags = params->flags;
  info.trace.format = device->format;
  info.trace.partition_count = IREE_ARRAYSIZE(kOrdinals);
  info.trace.is_verified = device->is_verified;
  info.result_length = sizeof(FakeResult);
  info.result_alignment = alignof(FakeResult);
  iree_hal_capture_set_initialize(queue_family, &info, SetVTable(), &set->base);
  device->partition_length = params->trace.partition_length;
  device->selections = std::move(selections);
  device->clock_holder_count += holds_clocks ? 1 : 0;
  ++device->set_count;
  *out_capture_set = &set.release()->base;
  return iree_ok_status();
}

iree_status_t QueryCounters(iree_hal_device_t* base_device,
                            const iree_hal_queue_family_t* queue_family,
                            iree_host_size_t capacity,
                            iree_hal_capture_counter_info_t* out_counters,
                            iree_host_size_t* out_count) {
  *out_count = 0;
  return iree_ok_status();
}

const iree_hal_device_vtable_t* DeviceVTable() {
  static const iree_hal_device_vtable_t vtable = [] {
    iree_hal_device_vtable_t value = {};
    value.query_capture_counters = QueryCounters;
    value.create_capture_set = CreateSet;
    return value;
  }();
  return &vtable;
}

// One chunk received by the sink.
struct Chunk {
  std::string content_type;
  iree_hal_profile_chunk_metadata_t metadata;
  std::string bytes;
};

struct RecordingSink {
  // HAL base object.
  iree_hal_resource_t resource;
  // Accepted chunks in order.
  std::vector<Chunk> chunks;
  // Writes to accept before rejecting one, or negative to accept all.
  int accepted_count_before_failure = -1;
};

iree_status_t WriteChunk(iree_hal_profile_sink_t* base_sink,
                         const iree_hal_profile_chunk_metadata_t* metadata,
                         iree_host_size_t iovec_count,
                         const iree_const_byte_span_t* iovecs) {
  RecordingSink* sink = reinterpret_cast<RecordingSink*>(base_sink);
  if (sink->accepted_count_before_failure >= 0 &&
      sink->accepted_count_before_failure-- == 0) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE, "sink rejected chunk");
  }
  Chunk chunk = {
      std::string(metadata->content_type.data, metadata->content_type.size),
      *metadata, ""};
  for (iree_host_size_t i = 0; i < iovec_count; ++i) {
    chunk.bytes.append(reinterpret_cast<const char*>(iovecs[i].data),
                       iovecs[i].data_length);
  }
  sink->chunks.push_back(std::move(chunk));
  return iree_ok_status();
}

const iree_hal_profile_sink_vtable_t* SinkVTable() {
  static const iree_hal_profile_sink_vtable_t vtable = {
      /*.destroy=*/[](iree_hal_profile_sink_t* sink) {},
      /*.begin_session=*/nullptr,
      /*.write=*/WriteChunk,
      /*.end_session=*/nullptr,
  };
  return &vtable;
}

// One written partition.
struct Trace {
  iree_hal_profile_chunk_metadata_t metadata;
  iree_hal_profile_executable_trace_record_t record;
  std::string bytes;
};

class TraceProfileTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_hal_resource_initialize(DeviceVTable(), &device_.resource);
    device_.family_spec.flags =
        IREE_HAL_QUEUE_FAMILY_SPEC_FLAG_COMMAND_CAPTURES;
    iree_hal_queue_family_initialize(
        reinterpret_cast<iree_hal_device_t*>(&device_), 0, &device_.family_spec,
        &device_.family);
    iree_hal_resource_initialize(SinkVTable(), &sink_.resource);
    metadata_ = iree_hal_profile_chunk_metadata_default();
    metadata_.session_id = 7;
  }

  void TearDown() override {
    iree_hal_trace_profile_free(profile_);
    EXPECT_EQ(0, device_.set_count);
    EXPECT_EQ(0, device_.clock_holder_count);
  }

  iree_status_t Create() {
    iree_hal_trace_profile_params_t params = {};
    params.options = &options_;
    params.queue_family = &device_.family;
    params.physical_device_ordinal = 3;
    params.attribution = IREE_HAL_PROFILE_COLLECTION_ATTRIBUTION_DEVICE;
    params.detects_contention = true;
    return iree_hal_trace_profile_create(&params, iree_allocator_system(),
                                         &profile_);
  }

  // Fills |result_| with a complete trace of |bytes| in the first partition and
  // none in the second.
  void WriteResult(const std::string& bytes) {
    result_ = {};
    result_.partitions[0].header.complete = 1;
    result_.partitions[0].header.length = static_cast<uint32_t>(bytes.size());
    memcpy(result_.partitions[0].bytes, bytes.data(), bytes.size());
    result_.partitions[1].header.complete = 1;
  }

  bool Deliver(uint64_t submission_id = 0) {
    iree_hal_profile_executable_trace_record_t trace =
        iree_hal_profile_executable_trace_record_default();
    trace.submission_id = submission_id;
    trace.queue_ordinal = 2;
    trace.stream_id = 5;
    return iree_hal_trace_profile_deliver(
        profile_, &trace, iree_make_const_byte_span(&result_, sizeof(result_)));
  }

  iree_status_t Flush() {
    return iree_hal_trace_profile_flush(
        profile_, reinterpret_cast<iree_hal_profile_sink_t*>(&sink_),
        &metadata_, iree_hal_trace_profile_is_ready(profile_));
  }

  std::vector<Trace> Traces() const {
    std::vector<Trace> traces;
    for (const Chunk& chunk : sink_.chunks) {
      if (chunk.content_type !=
          std::string(IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLE_TRACES.data,
                      IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLE_TRACES.size)) {
        continue;
      }
      Trace trace = {};
      trace.metadata = chunk.metadata;
      memcpy(&trace.record, chunk.bytes.data(), sizeof(trace.record));
      trace.bytes = chunk.bytes.substr(sizeof(trace.record));
      EXPECT_EQ(sizeof(trace.record), trace.record.record_length);
      EXPECT_EQ(trace.bytes.size(), trace.record.data_length);
      traces.push_back(trace);
    }
    return traces;
  }

  // Returns the latest collection record and stores its message.
  iree_hal_profile_collection_record_t Collection(
      std::string* out_message = nullptr) const {
    iree_hal_profile_collection_record_t record = {};
    if (sink_.chunks.empty() ||
        sink_.chunks.back().bytes.size() < sizeof(record)) {
      ADD_FAILURE() << "no collection record";
      return record;
    }
    const std::string& bytes = sink_.chunks.back().bytes;
    memcpy(&record, bytes.data(), sizeof(record));
    EXPECT_EQ(IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_TRACES,
              record.data_family);
    EXPECT_EQ(bytes.size(), sizeof(record) + record.message_length);
    if (out_message) {
      *out_message = bytes.substr(sizeof(record));
    }
    return record;
  }

  FakeDevice device_ = {};
  FakeResult result_ = {};
  RecordingSink sink_ = {};
  iree_hal_profile_chunk_metadata_t metadata_;
  iree_hal_device_profiling_options_t options_ = {};
  iree_hal_trace_profile_t* profile_ = nullptr;
};

TEST_F(TraceProfileTest, CreatePassesTheSelectionOn) {
  const iree_string_pair_t selection = iree_make_cstring_pair("lane", "2");
  options_.executable_traces.partition_length = 4096;
  options_.executable_traces.selections = {1, &selection};
  IREE_ASSERT_OK(Create());
  EXPECT_EQ(4096u, device_.partition_length);
  ASSERT_EQ(1u, device_.selections.size());
  EXPECT_EQ("lane", device_.selections[0].first);
  EXPECT_EQ("2", device_.selections[0].second);
  EXPECT_EQ(1, device_.set_count);
  EXPECT_EQ(1, device_.clock_holder_count);

  IREE_ASSERT_OK(Flush());
  std::string message;
  const auto collection = Collection(&message);
  EXPECT_EQ("lane=2", message);
  EXPECT_EQ(IREE_HAL_PROFILE_COLLECTION_STATE_COMPLETE, collection.state);
  EXPECT_EQ(IREE_HAL_PROFILE_COLLECTION_FLAG_STABLE_CLOCKS |
                IREE_HAL_PROFILE_COLLECTION_FLAG_DETECTS_CONTENTION,
            collection.flags);
  EXPECT_EQ(IREE_HAL_PROFILE_COLLECTION_ATTRIBUTION_DEVICE,
            collection.attribution);
  EXPECT_EQ(3u, collection.physical_device_ordinal);
  EXPECT_EQ(1u, collection.operation_limit);
}

TEST_F(TraceProfileTest, RejectsRequestsTheDeviceCannotServe) {
  const iree_string_pair_t selection = iree_make_cstring_pair("color", "red");
  options_.executable_traces.selections = {1, &selection};
  IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND, Create());
  EXPECT_EQ(nullptr, profile_);

  options_.executable_traces.selections = iree_string_pair_list_empty();
  device_.format = IREE_SV("other");
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED, Create());
  EXPECT_EQ(nullptr, profile_);
  EXPECT_EQ(0, device_.set_count);

  device_.family_spec.flags = 0;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED, Create());
}

TEST_F(TraceProfileTest, MissingClocksAndVerificationAreReported) {
  device_.clock_status = IREE_STATUS_UNAVAILABLE;
  device_.is_verified = false;
  IREE_ASSERT_OK(Create());
  EXPECT_EQ(0, device_.clock_holder_count);
  IREE_ASSERT_OK(Flush());
  std::string message;
  const auto collection = Collection(&message);
  EXPECT_EQ(IREE_HAL_PROFILE_COLLECTION_FLAG_UNVERIFIED |
                IREE_HAL_PROFILE_COLLECTION_FLAG_DETECTS_CONTENTION,
            collection.flags);
  EXPECT_NE(std::string::npos, message.find("clocks were not held stable"));
  EXPECT_NE(std::string::npos, message.find("clocks in use"));
}

TEST_F(TraceProfileTest, WritesOneChunkForEachPartition) {
  IREE_ASSERT_OK(Create());
  ASSERT_TRUE(iree_hal_trace_profile_claim(profile_));
  EXPECT_FALSE(iree_hal_trace_profile_is_ready(profile_));
  WriteResult("tokens");
  result_.contended = 1;
  result_.partitions[0].header.flags =
      IREE_HAL_CAPTURE_TRACE_PARTITION_FLAG_TRUNCATED;
  result_.partitions[0].header.dropped_count = 9;
  result_.partitions[1].header.flags =
      IREE_HAL_CAPTURE_TRACE_PARTITION_FLAG_INCOMPLETE;
  ASSERT_TRUE(Deliver(/*submission_id=*/11));
  EXPECT_TRUE(iree_hal_trace_profile_is_ready(profile_));
  IREE_ASSERT_OK(Flush());

  const std::vector<Trace> traces = Traces();
  ASSERT_EQ(2u, traces.size());
  for (const Trace& trace : traces) {
    EXPECT_EQ(IREE_HAL_PROFILE_EXECUTABLE_TRACE_FORMAT_AMDGPU_ATT,
              trace.record.format);
    EXPECT_EQ(1u, trace.record.trace_id);
    EXPECT_EQ(11u, trace.record.submission_id);
    EXPECT_EQ(3u, trace.record.physical_device_ordinal);
    EXPECT_EQ(7u, trace.metadata.session_id);
    EXPECT_EQ(2u, trace.metadata.queue_ordinal);
    EXPECT_EQ(5u, trace.metadata.stream_id);
    EXPECT_EQ(IREE_HAL_PROFILE_CHUNK_FLAG_TRUNCATED, trace.metadata.flags);
  }
  EXPECT_EQ(1u, traces[0].record.shader_engine);
  EXPECT_EQ("tokens", traces[0].bytes);
  EXPECT_EQ(IREE_HAL_PROFILE_EXECUTABLE_TRACE_FLAG_CONTENDED |
                IREE_HAL_PROFILE_EXECUTABLE_TRACE_FLAG_TRUNCATED,
            traces[0].record.flags);
  EXPECT_EQ(9u, traces[0].metadata.dropped_record_count);
  EXPECT_EQ(4u, traces[1].record.shader_engine);
  EXPECT_EQ("", traces[1].bytes);
  EXPECT_EQ(IREE_HAL_PROFILE_EXECUTABLE_TRACE_FLAG_CONTENDED |
                IREE_HAL_PROFILE_EXECUTABLE_TRACE_FLAG_INCOMPLETE,
            traces[1].record.flags);
  EXPECT_EQ(0u, traces[1].metadata.dropped_record_count);

  const auto collection = Collection();
  EXPECT_EQ(IREE_HAL_PROFILE_COLLECTION_STATE_COMPLETE, collection.state);
  EXPECT_EQ(1u, collection.selected_count);
  EXPECT_EQ(1u, collection.delivered_count);
  EXPECT_EQ(1u, collection.contended_count);
}

TEST_F(TraceProfileTest, HoldsOneTraceUntilItIsRecycled) {
  options_.executable_traces.max_trace_count = 2;
  IREE_ASSERT_OK(Create());
  ASSERT_TRUE(iree_hal_trace_profile_claim(profile_));
  EXPECT_FALSE(iree_hal_trace_profile_claim(profile_));
  WriteResult("first");
  ASSERT_TRUE(Deliver());
  EXPECT_FALSE(iree_hal_trace_profile_claim(profile_));
  IREE_ASSERT_OK(Flush());
  EXPECT_FALSE(iree_hal_trace_profile_claim(profile_));
  iree_hal_trace_profile_recycle(profile_);

  ASSERT_TRUE(iree_hal_trace_profile_claim(profile_));
  WriteResult("second");
  ASSERT_TRUE(Deliver());
  IREE_ASSERT_OK(Flush());
  iree_hal_trace_profile_recycle(profile_);
  auto collection = Collection();
  EXPECT_EQ(IREE_HAL_PROFILE_COLLECTION_STATE_PARTIAL, collection.state);
  EXPECT_EQ(IREE_HAL_PROFILE_COLLECTION_REASON_BUSY, collection.reasons);
  EXPECT_EQ(5u, collection.selected_count);
  EXPECT_EQ(2u, collection.delivered_count);
  EXPECT_EQ(3u, collection.skipped_count);

  EXPECT_FALSE(iree_hal_trace_profile_claim(profile_));
  IREE_ASSERT_OK(Flush());
  collection = Collection();
  EXPECT_EQ(IREE_HAL_PROFILE_COLLECTION_REASON_BUSY |
                IREE_HAL_PROFILE_COLLECTION_REASON_LIMIT,
            collection.reasons);
  EXPECT_EQ(4u, collection.skipped_count);

  const std::vector<Trace> traces = Traces();
  ASSERT_EQ(4u, traces.size());
  EXPECT_EQ("first", traces[0].bytes);
  EXPECT_EQ(1u, traces[1].record.trace_id);
  EXPECT_EQ("second", traces[2].bytes);
  EXPECT_EQ(2u, traces[3].record.trace_id);
}

TEST_F(TraceProfileTest, CancelRestoresTheLimit) {
  IREE_ASSERT_OK(Create());
  ASSERT_TRUE(iree_hal_trace_profile_claim(profile_));
  iree_hal_trace_profile_cancel(profile_);
  ASSERT_TRUE(iree_hal_trace_profile_claim(profile_));
  iree_hal_trace_profile_cancel(profile_);
  IREE_ASSERT_OK(Flush());
  EXPECT_EQ(0u, Collection().selected_count);
}

TEST_F(TraceProfileTest, DiscardedTracesFreeTheRange) {
  options_.executable_traces.max_trace_count = 3;
  IREE_ASSERT_OK(Create());
  ASSERT_TRUE(iree_hal_trace_profile_claim(profile_));
  result_ = {};
  EXPECT_FALSE(Deliver());
  EXPECT_FALSE(iree_hal_trace_profile_is_ready(profile_));
  iree_hal_trace_profile_lose(
      profile_, IREE_HAL_PROFILE_COLLECTION_REASON_INVALID_RESULT);
  ASSERT_TRUE(iree_hal_trace_profile_claim(profile_));
  iree_hal_trace_profile_lose(profile_,
                              IREE_HAL_PROFILE_COLLECTION_REASON_CAPACITY);
  iree_hal_trace_profile_skip(
      profile_, IREE_HAL_PROFILE_COLLECTION_REASON_APPLICATION_CAPTURE);
  IREE_ASSERT_OK(Flush());
  EXPECT_TRUE(Traces().empty());
  const auto collection = Collection();
  EXPECT_EQ(IREE_HAL_PROFILE_COLLECTION_STATE_PARTIAL, collection.state);
  EXPECT_EQ(IREE_HAL_PROFILE_COLLECTION_REASON_INVALID_RESULT |
                IREE_HAL_PROFILE_COLLECTION_REASON_CAPACITY |
                IREE_HAL_PROFILE_COLLECTION_REASON_APPLICATION_CAPTURE,
            collection.reasons);
  EXPECT_EQ(3u, collection.selected_count);
  EXPECT_EQ(2u, collection.lost_count);
  EXPECT_EQ(1u, collection.skipped_count);
  EXPECT_TRUE(iree_hal_trace_profile_claim(profile_));
  iree_hal_trace_profile_cancel(profile_);
}

TEST_F(TraceProfileTest, FailedWritesContinueWithTheSamePartition) {
  IREE_ASSERT_OK(Create());
  ASSERT_TRUE(iree_hal_trace_profile_claim(profile_));
  WriteResult("tokens");
  ASSERT_TRUE(Deliver());
  sink_.accepted_count_before_failure = 1;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNAVAILABLE, Flush());
  EXPECT_TRUE(iree_hal_trace_profile_is_ready(profile_));
  IREE_ASSERT_OK(Flush());
  const std::vector<Trace> traces = Traces();
  ASSERT_EQ(2u, traces.size());
  EXPECT_EQ(1u, traces[0].record.shader_engine);
  EXPECT_EQ(4u, traces[1].record.shader_engine);
}

}  // namespace
}  // namespace iree::hal
