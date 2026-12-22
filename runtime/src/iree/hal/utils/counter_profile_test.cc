// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/utils/counter_profile.h"

#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace iree::hal {
namespace {

// A device whose capture results are one word of status followed by one value
// for every selected counter.
struct FakeDevice {
  // HAL base object.
  iree_hal_resource_t resource;
  // Only family.
  iree_hal_queue_family_t family;
  // Specification of |family|.
  iree_hal_queue_family_spec_t family_spec;
  // Counters returned by the enumeration.
  std::vector<iree_hal_capture_counter_info_t> counters;
  // Most counters one set can hold.
  iree_host_size_t set_capacity = 8;
  // Result of creating a set with stable clocks.
  iree_status_code_t clock_status = IREE_STATUS_OK;
  // Live sets that hold the clocks.
  int clock_holder_count = 0;
  // Live sets.
  int set_count = 0;
};

// Values of the first result word.
enum : uint64_t { kIncomplete = 0, kComplete = 1, kContended = 2 };

struct FakeSet {
  // HAL base object.
  iree_hal_capture_set_t base;
  // Owner outliving the set.
  FakeDevice* device;
  // Layout referenced by the base object.
  std::vector<iree_hal_capture_set_counter_t> counters;
};

void DestroySet(iree_hal_capture_set_t* base_set) {
  FakeSet* set = reinterpret_cast<FakeSet*>(base_set);
  --set->device->set_count;
  if (base_set->info.flags & IREE_HAL_CAPTURE_SET_FLAG_STABLE_CLOCKS) {
    --set->device->clock_holder_count;
  }
  delete set;
}

iree_status_t DecodeSet(const iree_hal_capture_set_t* set,
                        iree_const_byte_span_t result,
                        iree_hal_capture_value_t* out_values,
                        iree_hal_capture_result_flags_t* out_flags) {
  const uint64_t* words = reinterpret_cast<const uint64_t*>(result.data);
  if (words[0] == kIncomplete) {
    return iree_make_status(IREE_STATUS_DATA_LOSS, "no result");
  }
  for (iree_host_size_t i = 0; i < set->info.value_count; ++i) {
    out_values[i].u64 = words[1 + i];
  }
  *out_flags = words[0] == kContended ? IREE_HAL_CAPTURE_RESULT_FLAG_CONTENDED
                                      : IREE_HAL_CAPTURE_RESULT_FLAG_NONE;
  return iree_ok_status();
}

const iree_hal_capture_set_vtable_t* SetVTable() {
  static const iree_hal_capture_set_vtable_t vtable = {
      /*.destroy=*/DestroySet,
      /*.decode=*/DecodeSet,
  };
  return &vtable;
}

iree_status_t QueryCounters(iree_hal_device_t* base_device,
                            const iree_hal_queue_family_t* queue_family,
                            iree_host_size_t capacity,
                            iree_hal_capture_counter_info_t* out_counters,
                            iree_host_size_t* out_count) {
  FakeDevice* device = reinterpret_cast<FakeDevice*>(base_device);
  *out_count = device->counters.size();
  if (capacity < device->counters.size()) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE, "capacity");
  }
  std::copy(device->counters.begin(), device->counters.end(), out_counters);
  return iree_ok_status();
}

iree_status_t CreateSet(iree_hal_device_t* base_device,
                        const iree_hal_queue_family_t* queue_family,
                        const iree_hal_capture_set_params_t* params,
                        iree_hal_capture_set_t** out_capture_set) {
  FakeDevice* device = reinterpret_cast<FakeDevice*>(base_device);
  if (params->counter_count > device->set_capacity) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED, "too many");
  }
  const bool holds_clocks =
      (params->flags & IREE_HAL_CAPTURE_SET_FLAG_STABLE_CLOCKS) != 0;
  if (holds_clocks && device->clock_status != IREE_STATUS_OK) {
    return iree_make_status(device->clock_status, "clocks in use");
  }
  auto set = std::make_unique<FakeSet>();
  set->device = device;
  uint32_t value_count = 0;
  for (iree_host_size_t i = 0; i < params->counter_count; ++i) {
    const iree_hal_capture_counter_info_t& info =
        device->counters[params->counter_ids[i]];
    set->counters.push_back({info.id, value_count, info.value_count});
    value_count += info.value_count;
  }
  iree_hal_capture_set_info_t info = {};
  info.flags = params->flags;
  info.counter_count = set->counters.size();
  info.counters = set->counters.data();
  info.value_count = value_count;
  info.result_length = (1 + value_count) * sizeof(uint64_t);
  info.result_alignment = sizeof(uint64_t);
  iree_hal_capture_set_initialize(queue_family, &info, SetVTable(), &set->base);
  ++device->set_count;
  device->clock_holder_count += holds_clocks ? 1 : 0;
  *out_capture_set = &set.release()->base;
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
  iree_hal_profile_chunk_flags_t flags;
  uint64_t dropped_record_count;
  std::string bytes;
};

struct RecordingSink {
  // HAL base object.
  iree_hal_resource_t resource;
  // Accepted chunks in order.
  std::vector<Chunk> chunks;
  // Writes to reject before accepting again.
  int failure_count = 0;

  std::vector<Chunk> Find(iree_string_view_t content_type) const {
    std::vector<Chunk> matches;
    for (const Chunk& chunk : chunks) {
      if (chunk.content_type ==
          std::string(content_type.data, content_type.size)) {
        matches.push_back(chunk);
      }
    }
    return matches;
  }
};

iree_status_t WriteChunk(iree_hal_profile_sink_t* base_sink,
                         const iree_hal_profile_chunk_metadata_t* metadata,
                         iree_host_size_t iovec_count,
                         const iree_const_byte_span_t* iovecs) {
  RecordingSink* sink = reinterpret_cast<RecordingSink*>(base_sink);
  if (sink->failure_count) {
    --sink->failure_count;
    return iree_make_status(IREE_STATUS_UNAVAILABLE, "sink rejected chunk");
  }
  Chunk chunk = {
      std::string(metadata->content_type.data, metadata->content_type.size),
      metadata->flags, metadata->dropped_record_count, ""};
  for (iree_host_size_t i = 0; i < iovec_count; ++i) {
    if (iovecs[i].data_length) {
      chunk.bytes.append(reinterpret_cast<const char*>(iovecs[i].data),
                         iovecs[i].data_length);
    }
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

template <typename Record>
Record RecordAt(const std::string& bytes, size_t offset = 0) {
  Record record;
  EXPECT_LE(offset + sizeof(record), bytes.size());
  memcpy(&record, bytes.data() + offset, sizeof(record));
  return record;
}

// One decoded sample.
struct Sample {
  iree_hal_profile_counter_sample_record_t record;
  std::vector<uint64_t> values;
};

class CounterProfileTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_hal_resource_initialize(DeviceVTable(), &device_.resource);
    device_.family_spec.flags =
        IREE_HAL_QUEUE_FAMILY_SPEC_FLAG_COMMAND_CAPTURES;
    iree_hal_queue_family_initialize(
        reinterpret_cast<iree_hal_device_t*>(&device_), 0, &device_.family_spec,
        &device_.family);
    AddCounter("BUSY", IREE_HAL_CAPTURE_METRIC_NATIVE,
               IREE_HAL_CAPTURE_COUNTER_FLAG_NONE, 1);
    device_.counters.back().unit = IREE_HAL_CAPTURE_UNIT_CYCLES;
    AddCounter("WAVES_DRAFT", IREE_HAL_CAPTURE_METRIC_SUBGROUPS,
               IREE_HAL_CAPTURE_COUNTER_FLAG_NONE, 1);
    AddCounter("WAVES", IREE_HAL_CAPTURE_METRIC_SUBGROUPS,
               IREE_HAL_CAPTURE_COUNTER_FLAG_VERIFIED, 2);
    AddCounter("ITEMS", IREE_HAL_CAPTURE_METRIC_WORKITEMS,
               IREE_HAL_CAPTURE_COUNTER_FLAG_VERIFIED, 1);
    iree_hal_resource_initialize(SinkVTable(), &sink_.resource);
    metadata_ = iree_hal_profile_chunk_metadata_default();
    metadata_.session_id = 7;
  }

  void TearDown() override {
    iree_hal_counter_profile_release(profile_);
    EXPECT_EQ(0, device_.set_count);
    EXPECT_EQ(0, device_.clock_holder_count);
  }

  void AddCounter(const char* name, iree_hal_capture_metric_t metric,
                  iree_hal_capture_counter_flags_t flags,
                  uint32_t value_count) {
    iree_hal_capture_counter_info_t info = {};
    info.id = device_.counters.size();
    info.metric = metric;
    info.unit = IREE_HAL_CAPTURE_UNIT_COUNT;
    info.attribution = IREE_HAL_CAPTURE_ATTRIBUTION_INTERVAL;
    info.flags = flags;
    info.value_count = value_count;
    info.name = iree_make_cstring_view(name);
    info.group = IREE_SV("UNIT");
    info.description = IREE_SV("Counts things.");
    device_.counters.push_back(info);
  }

  iree_status_t Create(std::vector<iree_string_view_t> names = {}) {
    iree_hal_profile_counter_set_selection_t selection = {};
    selection.counter_name_count = names.size();
    selection.counter_names = names.data();
    if (!names.empty()) {
      options_.counter_set_count = 1;
      options_.counter_sets = &selection;
    }
    iree_hal_counter_profile_params_t params = {};
    params.options = &options_;
    params.queue_family = &device_.family;
    params.physical_device_ordinal = 3;
    params.detects_contention = true;
    iree_status_t status = iree_hal_counter_profile_create(
        &params, iree_allocator_system(), &profile_);
    options_.counter_set_count = 0;
    options_.counter_sets = nullptr;
    return status;
  }

  void Deliver(uint64_t state, std::vector<uint64_t> values,
               uint64_t submission_id = 0) {
    values.insert(values.begin(), state);
    iree_hal_profile_counter_sample_record_t sample =
        iree_hal_profile_counter_sample_record_default();
    sample.scope = IREE_HAL_PROFILE_COUNTER_SAMPLE_SCOPE_DISPATCH;
    sample.submission_id = submission_id;
    iree_hal_counter_profile_deliver(
        profile_, &sample,
        iree_make_const_byte_span(values.data(), sizeof(uint64_t)),
        iree_make_const_byte_span(values.data() + 1,
                                  (values.size() - 1) * sizeof(uint64_t)));
  }

  iree_status_t Flush(uint64_t end_position) {
    return iree_hal_counter_profile_flush(
        profile_, reinterpret_cast<iree_hal_profile_sink_t*>(&sink_),
        &metadata_, end_position);
  }
  iree_status_t Flush() {
    return Flush(iree_hal_counter_profile_position(profile_));
  }

  std::vector<Sample> Samples() const {
    std::vector<Sample> samples;
    for (const Chunk& chunk :
         sink_.Find(IREE_HAL_PROFILE_CONTENT_TYPE_COUNTER_SAMPLES)) {
      for (size_t offset = 0; offset < chunk.bytes.size();) {
        Sample sample;
        sample.record = RecordAt<iree_hal_profile_counter_sample_record_t>(
            chunk.bytes, offset);
        for (uint32_t i = 0; i < sample.record.sample_value_count; ++i) {
          sample.values.push_back(RecordAt<uint64_t>(
              chunk.bytes, offset + sizeof(sample.record) + i * 8));
        }
        offset += sample.record.record_length;
        samples.push_back(sample);
      }
    }
    return samples;
  }

  // Returns the latest collection record and stores its message.
  iree_hal_profile_collection_record_t Collection(
      std::string* out_message = nullptr) const {
    const std::vector<Chunk> chunks =
        sink_.Find(IREE_HAL_PROFILE_CONTENT_TYPE_COLLECTIONS);
    if (chunks.empty()) {
      ADD_FAILURE() << "no collection record";
      return {};
    }
    const std::string& bytes = chunks.back().bytes;
    auto record = RecordAt<iree_hal_profile_collection_record_t>(bytes);
    EXPECT_EQ(bytes.size(), record.record_length);
    EXPECT_EQ(bytes.size(), sizeof(record) + record.message_length);
    if (out_message) {
      *out_message = bytes.substr(sizeof(record));
    }
    return record;
  }

  // Returns the written names of all counters in set order.
  std::vector<std::string> CounterNames() const {
    std::vector<std::string> names;
    for (const Chunk& chunk :
         sink_.Find(IREE_HAL_PROFILE_CONTENT_TYPE_COUNTERS)) {
      auto record = RecordAt<iree_hal_profile_counter_record_t>(chunk.bytes);
      names.push_back(chunk.bytes.substr(
          sizeof(record) + record.block_name_length, record.name_length));
    }
    return names;
  }

  FakeDevice device_ = {};
  RecordingSink sink_ = {};
  iree_hal_profile_chunk_metadata_t metadata_;
  iree_hal_device_profiling_options_t options_ = {};
  iree_hal_counter_profile_t* profile_ = nullptr;
};

TEST_F(CounterProfileTest, DefaultSelectsOneCounterPerCommonMetric) {
  IREE_ASSERT_OK(Create());
  Deliver(kComplete, {64, 2, 3}, /*submission_id=*/9);
  IREE_ASSERT_OK(Flush());

  EXPECT_EQ(CounterNames(),
            (std::vector<std::string>{"workitems", "subgroups"}));
  const std::vector<Chunk> counters =
      sink_.Find(IREE_HAL_PROFILE_CONTENT_TYPE_COUNTERS);
  ASSERT_EQ(2u, counters.size());
  auto counter = RecordAt<iree_hal_profile_counter_record_t>(counters[1].bytes);
  EXPECT_EQ(counters[1].bytes.size(), counter.record_length);
  EXPECT_EQ("UNITsubgroupsWAVES: Counts things.",
            counters[1].bytes.substr(sizeof(counter)));
  EXPECT_EQ(IREE_HAL_PROFILE_COUNTER_UNIT_COUNT, counter.unit);
  EXPECT_EQ(1u, counter.sample_value_offset);
  EXPECT_EQ(2u, counter.sample_value_count);

  const std::vector<Sample> samples = Samples();
  ASSERT_EQ(1u, samples.size());
  EXPECT_EQ((std::vector<uint64_t>{64, 2, 3}), samples[0].values);
  EXPECT_EQ(9u, samples[0].record.submission_id);
  EXPECT_EQ(3u, samples[0].record.physical_device_ordinal);
  EXPECT_EQ(counter.counter_set_id, samples[0].record.counter_set_id);
  EXPECT_NE(0u, samples[0].record.sample_id);

  const iree_hal_profile_collection_record_t collection = Collection();
  EXPECT_EQ(IREE_HAL_PROFILE_COLLECTION_STATE_COMPLETE, collection.state);
  EXPECT_EQ(IREE_HAL_DEVICE_PROFILING_DATA_COUNTER_SAMPLES,
            collection.data_family);
  EXPECT_EQ(counter.counter_set_id, collection.counter_set_id);
  EXPECT_EQ(IREE_HAL_PROFILE_COLLECTION_ATTRIBUTION_OPERATION,
            collection.attribution);
  EXPECT_EQ(IREE_HAL_PROFILE_COLLECTION_FLAG_STABLE_CLOCKS |
                IREE_HAL_PROFILE_COLLECTION_FLAG_DETECTS_CONTENTION,
            collection.flags);
  EXPECT_EQ(1u, collection.selected_count);
  EXPECT_EQ(1u, collection.delivered_count);
}

TEST_F(CounterProfileTest, DefaultShrinksToWhatTheHardwareCounts) {
  device_.set_capacity = 1;
  IREE_ASSERT_OK(Create());
  IREE_ASSERT_OK(Flush());
  EXPECT_EQ(CounterNames(), (std::vector<std::string>{"workitems"}));
}

TEST_F(CounterProfileTest, NamesSelectNativeAndCommonCounters) {
  device_.counters[0].attribution = IREE_HAL_CAPTURE_ATTRIBUTION_DEVICE;
  IREE_ASSERT_OK(Create({IREE_SV("BUSY"), IREE_SV("subgroups")}));
  IREE_ASSERT_OK(Flush());
  EXPECT_EQ(CounterNames(), (std::vector<std::string>{"BUSY", "subgroups"}));
  const iree_hal_profile_collection_record_t collection = Collection();
  EXPECT_EQ(IREE_HAL_PROFILE_COLLECTION_ATTRIBUTION_DEVICE,
            collection.attribution);
  EXPECT_TRUE(collection.flags & IREE_HAL_PROFILE_COLLECTION_FLAG_UNVERIFIED);
}

TEST_F(CounterProfileTest, RejectsSelectionsItCannotHonor) {
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNAVAILABLE, Create({IREE_SV("MISSING")}));
  // Named by the common vocabulary but absent from this device.
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNAVAILABLE,
                        Create({IREE_SV("instructions")}));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        Create({IREE_SV("WAVES"), IREE_SV("subgroups")}));
  device_.set_capacity = 1;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        Create({IREE_SV("WAVES"), IREE_SV("ITEMS")}));
  device_.counters[0].value_type = IREE_HAL_CAPTURE_VALUE_TYPE_FLOAT64;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED, Create({IREE_SV("BUSY")}));
  options_.counter_set_count = 2;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED, Create());
  device_.family_spec.flags = 0;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED, Create());
  EXPECT_EQ(nullptr, profile_);
  EXPECT_TRUE(sink_.chunks.empty());
}

TEST_F(CounterProfileTest, MissingClocksAreReported) {
  device_.clock_status = IREE_STATUS_UNAVAILABLE;
  IREE_ASSERT_OK(Create());
  IREE_ASSERT_OK(Flush());
  std::string message;
  const iree_hal_profile_collection_record_t collection = Collection(&message);
  EXPECT_FALSE(collection.flags &
               IREE_HAL_PROFILE_COLLECTION_FLAG_STABLE_CLOCKS);
  EXPECT_NE(std::string::npos, message.find("UNAVAILABLE")) << message;
}

TEST_F(CounterProfileTest, EndReleasesClocksBeforeRecordingsDo) {
  IREE_ASSERT_OK(Create());
  iree_hal_counter_profile_retain(profile_);
  EXPECT_EQ(1, device_.clock_holder_count);
  iree_hal_counter_profile_end(profile_);
  iree_hal_counter_profile_release(profile_);
  EXPECT_EQ(0, device_.clock_holder_count);
  EXPECT_NE(nullptr, iree_hal_counter_profile_capture_set(profile_));
}

TEST_F(CounterProfileTest, FilterIgnoresTheQueue) {
  options_.capture_filter.flags =
      IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_EXECUTABLE_FUNCTION_PATTERN |
      IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_COMMAND_INDEX |
      IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_QUEUE_ORDINAL;
  std::string pattern = "scale_*";
  options_.capture_filter.executable_function_pattern =
      iree_make_string_view(pattern.data(), pattern.size());
  options_.capture_filter.command_index = 2;
  options_.capture_filter.queue_ordinal = 5;
  IREE_ASSERT_OK(Create());
  pattern.assign("changed");
  EXPECT_TRUE(
      iree_hal_counter_profile_selects(profile_, 1, 2, IREE_SV("scale_add")));
  EXPECT_FALSE(
      iree_hal_counter_profile_selects(profile_, 1, 3, IREE_SV("scale_add")));
  EXPECT_FALSE(
      iree_hal_counter_profile_selects(profile_, 1, 2, IREE_SV("add")));
}

TEST_F(CounterProfileTest, LimitBoundsReservations) {
  options_.counter_samples.max_sample_count = 3;
  IREE_ASSERT_OK(Create());
  EXPECT_EQ(3u, iree_hal_counter_profile_limit(profile_));
  EXPECT_EQ(2u, iree_hal_counter_profile_reserve(profile_, 2));
  EXPECT_EQ(1u, iree_hal_counter_profile_reserve(profile_, 2));
  EXPECT_EQ(0u, iree_hal_counter_profile_reserve(profile_, 2));
  IREE_ASSERT_OK(Flush());
  EXPECT_EQ(3u, Collection().operation_limit);
}

TEST_F(CounterProfileTest, AccountsForEveryDispatch) {
  IREE_ASSERT_OK(Create());
  Deliver(kComplete, {1, 1, 1});
  Deliver(kContended, {2, 2, 2});
  Deliver(kIncomplete, {3, 3, 3});
  iree_hal_counter_profile_skip(
      profile_, IREE_HAL_PROFILE_COLLECTION_REASON_RECORDING, 4);
  iree_hal_counter_profile_lose(profile_,
                                IREE_HAL_PROFILE_COLLECTION_REASON_LIMIT, 2);
  IREE_ASSERT_OK(Flush());

  const std::vector<Sample> samples = Samples();
  ASSERT_EQ(2u, samples.size());
  EXPECT_FALSE(samples[0].record.flags &
               IREE_HAL_PROFILE_COUNTER_SAMPLE_FLAG_CONTENDED);
  EXPECT_TRUE(samples[1].record.flags &
              IREE_HAL_PROFILE_COUNTER_SAMPLE_FLAG_CONTENDED);

  const iree_hal_profile_collection_record_t collection = Collection();
  EXPECT_EQ(IREE_HAL_PROFILE_COLLECTION_STATE_PARTIAL, collection.state);
  EXPECT_EQ(IREE_HAL_PROFILE_COLLECTION_REASON_RECORDING |
                IREE_HAL_PROFILE_COLLECTION_REASON_LIMIT |
                IREE_HAL_PROFILE_COLLECTION_REASON_INVALID_RESULT,
            collection.reasons);
  EXPECT_EQ(9u, collection.selected_count);
  EXPECT_EQ(2u, collection.delivered_count);
  EXPECT_EQ(4u, collection.skipped_count);
  EXPECT_EQ(3u, collection.lost_count);
  EXPECT_EQ(1u, collection.contended_count);
}

TEST_F(CounterProfileTest, FullStorageLosesSamples) {
  options_.counter_samples.max_sample_count = 2;
  IREE_ASSERT_OK(Create());
  Deliver(kComplete, {1, 1, 1});
  Deliver(kComplete, {2, 2, 2});
  Deliver(kComplete, {3, 3, 3});
  IREE_ASSERT_OK(Flush());
  const std::vector<Chunk> chunks =
      sink_.Find(IREE_HAL_PROFILE_CONTENT_TYPE_COUNTER_SAMPLES);
  ASSERT_EQ(1u, chunks.size());
  EXPECT_TRUE(chunks[0].flags & IREE_HAL_PROFILE_CHUNK_FLAG_TRUNCATED);
  EXPECT_EQ(1u, chunks[0].dropped_record_count);
  EXPECT_EQ(2u, Samples().size());
  EXPECT_EQ(IREE_HAL_PROFILE_COLLECTION_REASON_CAPACITY, Collection().reasons);
  EXPECT_EQ(1u, Collection().lost_count);
}

TEST_F(CounterProfileTest, FlushStopsAtThePosition) {
  options_.counter_samples.max_sample_count = 4;
  IREE_ASSERT_OK(Create());
  // Wrap the storage so that one flush spans both ends of it.
  Deliver(kComplete, {0, 0, 0});
  Deliver(kComplete, {1, 0, 0});
  Deliver(kComplete, {2, 0, 0});
  IREE_ASSERT_OK(Flush());
  Deliver(kComplete, {3, 0, 0});
  Deliver(kComplete, {4, 0, 0});
  const uint64_t position = iree_hal_counter_profile_position(profile_);
  Deliver(kComplete, {5, 0, 0});
  IREE_ASSERT_OK(Flush(position));
  EXPECT_EQ(5u, Samples().size());
  IREE_ASSERT_OK(Flush());
  const std::vector<Sample> samples = Samples();
  ASSERT_EQ(6u, samples.size());
  for (size_t i = 0; i < samples.size(); ++i) {
    EXPECT_EQ(i, samples[i].values[0]);
  }
}

TEST_F(CounterProfileTest, FailedWritesAreRetried) {
  IREE_ASSERT_OK(Create());
  Deliver(kComplete, {1, 2, 3});
  // Fail before the descriptions, then at the sample, then at the collection.
  sink_.failure_count = 1;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNAVAILABLE, Flush());
  EXPECT_TRUE(sink_.chunks.empty());
  IREE_ASSERT_OK(Flush());
  EXPECT_EQ(1u, Samples().size());

  Deliver(kComplete, {4, 5, 6});
  sink_.failure_count = 1;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNAVAILABLE, Flush());
  EXPECT_EQ(1u, Collection().delivered_count);
  IREE_ASSERT_OK(Flush());
  EXPECT_EQ(2u, Samples().size());
  EXPECT_EQ(2u, Collection().delivered_count);

  // Nothing changed, so nothing is written again.
  const size_t written_count = sink_.chunks.size();
  IREE_ASSERT_OK(Flush());
  EXPECT_EQ(written_count, sink_.chunks.size());
  EXPECT_EQ(2u, CounterNames().size());
}

}  // namespace
}  // namespace iree::hal
