// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cstdint>
#include <cstring>
#include <vector>

#include "iree/hal/api.h"
#include "iree/hal/command_buffer.h"
#include "iree/hal/testing/mock_device.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

constexpr iree_hal_queue_priority_t kPriority = IREE_HAL_QUEUE_PRIORITY_NORMAL;

iree_hal_queue_family_spec_t MakeFamily(
    iree_hal_queue_family_spec_flags_t flags) {
  iree_hal_queue_family_spec_t spec = {
      .name = IREE_SV("test"),
      .priority_count = 1,
      .priorities = &kPriority,
      .physical_device_affinity = 1,
      .role_flags = IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_DISPATCH |
                    IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER,
      .flags = flags,
  };
  return spec;
}

struct TestCaptureSet {
  iree_hal_capture_set_t base;
  // Set when the last reference is released.
  bool destroyed;
};

struct TestCommandBuffer {
  iree_hal_command_buffer_t base;
  // Status returned by the next begin or end; consumed by that call.
  iree_status_t next_status;
  // Accepted calls.
  uint32_t begin_count;
  uint32_t end_count;
};

iree_status_t TakeStatus(iree_hal_command_buffer_t* base) {
  auto* command_buffer = reinterpret_cast<TestCommandBuffer*>(base);
  iree_status_t status = command_buffer->next_status;
  command_buffer->next_status = iree_ok_status();
  return status;
}

class CaptureTest : public ::testing::Test {
 protected:
  static constexpr iree_device_size_t kResultLength = 64;
  static constexpr iree_device_size_t kResultAlignment = 16;

  void SetUp() override {
    const iree_hal_queue_family_spec_t families[2] = {
        MakeFamily(IREE_HAL_QUEUE_FAMILY_SPEC_FLAG_COMMAND_CAPTURES),
        MakeFamily(IREE_HAL_QUEUE_FAMILY_SPEC_FLAG_NONE),
    };
    iree_hal_device_queue_spec_t queues = {
        .family_count = 2,
        .families = families,
    };
    iree_hal_device_spec_params_t params = {.queues = &queues};
    iree_hal_device_spec_t* spec = nullptr;
    IREE_ASSERT_OK(
        iree_hal_device_spec_create(&params, iree_allocator_system(), &spec));
    iree_hal_mock_device_options_t options;
    iree_hal_mock_device_options_initialize(&options);
    options.device_spec = spec;
    iree_status_t status = iree_hal_mock_device_create(
        &options, iree_allocator_system(), &device_);
    iree_hal_device_spec_release(spec);
    IREE_ASSERT_OK(status);
    family_ = iree_hal_device_queue_family(device_, 0);
    plain_family_ = iree_hal_device_queue_family(device_, 1);

    capture_set_vtable_.destroy = [](iree_hal_capture_set_t* base) {
      reinterpret_cast<TestCaptureSet*>(base)->destroyed = true;
    };
    capture_set_vtable_.decode = [](const iree_hal_capture_set_t* base,
                                    iree_const_byte_span_t result,
                                    iree_hal_capture_value_t* out_values,
                                    iree_hal_capture_result_flags_t*) {
      std::memcpy(out_values, result.data,
                  base->info.value_count * sizeof(*out_values));
      return iree_ok_status();
    };
    const iree_hal_capture_set_info_t info = {
        .counter_count = 1,
        .counters = &counter_,
        .value_count = 2,
        .result_length = kResultLength,
        .result_alignment = kResultAlignment,
    };
    iree_hal_capture_set_initialize(family_, &info, &capture_set_vtable_,
                                    &capture_set_.base);

    command_buffer_vtable_.destroy = [](iree_hal_command_buffer_t*) {};
    command_buffer_vtable_.begin = [](iree_hal_command_buffer_t*) {
      return iree_ok_status();
    };
    command_buffer_vtable_.end = [](iree_hal_command_buffer_t*) {
      return iree_ok_status();
    };
    command_buffer_vtable_.begin_capture =
        [](iree_hal_command_buffer_t* base, iree_hal_capture_set_t*,
           iree_hal_buffer_ref_t, iree_hal_capture_flags_t) {
          IREE_RETURN_IF_ERROR(TakeStatus(base));
          ++reinterpret_cast<TestCommandBuffer*>(base)->begin_count;
          return iree_ok_status();
        };
    command_buffer_vtable_.end_capture = [](iree_hal_command_buffer_t* base) {
      IREE_RETURN_IF_ERROR(TakeStatus(base));
      ++reinterpret_cast<TestCommandBuffer*>(base)->end_count;
      return iree_ok_status();
    };
    command_buffer_vtable_.fill_buffer =
        [](iree_hal_command_buffer_t*, iree_hal_buffer_ref_t, const void*,
           iree_host_size_t, const iree_hal_fill_region_t*,
           iree_hal_fill_flags_t) { return iree_ok_status(); };
    Open(family_);

    buffer_ = Wrap(IREE_HAL_MEMORY_TYPE_HOST_LOCAL |
                   IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE);
  }

  void TearDown() override {
    iree_hal_buffer_release(buffer_);
    iree_hal_command_buffer_release(&command_buffer_.base);
    if (!capture_set_.destroyed) {
      iree_hal_capture_set_release(&capture_set_.base);
    }
    iree_hal_device_release(device_);
  }

  void Open(const iree_hal_queue_family_t* family) {
    validation_storage_.assign(
        iree_hal_command_buffer_validation_state_size(0, 2), 0);
    command_buffer_.next_status = iree_ok_status();
    command_buffer_.begin_count = command_buffer_.end_count = 0;
    iree_hal_command_buffer_initialize(
        family, /*mode=*/0,
        IREE_HAL_COMMAND_CATEGORY_DISPATCH | IREE_HAL_COMMAND_CATEGORY_TRANSFER,
        /*binding_capacity=*/2, validation_storage_.data(),
        &command_buffer_vtable_, &command_buffer_.base);
    IREE_ASSERT_OK(iree_hal_command_buffer_begin(&command_buffer_.base));
  }

  iree_hal_buffer_t* Wrap(iree_hal_memory_type_t type) {
    iree_hal_buffer_t* buffer = nullptr;
    IREE_EXPECT_OK(iree_hal_heap_buffer_wrap(
        iree_hal_buffer_placement_undefined(), type, IREE_HAL_MEMORY_ACCESS_ALL,
        IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_MAPPING,
        sizeof(storage_), iree_make_byte_span(storage_, sizeof(storage_)),
        iree_hal_buffer_release_callback_null(), iree_allocator_system(),
        &buffer));
    return buffer;
  }

  iree_status_t Begin(iree_hal_buffer_ref_t target,
                      iree_hal_capture_flags_t flags = 0) {
    return iree_hal_command_buffer_begin_capture(
        &command_buffer_.base, &capture_set_.base, target, flags);
  }

  iree_status_t End() {
    return iree_hal_command_buffer_end_capture(&command_buffer_.base);
  }

  iree_status_t Validate(iree_hal_buffer_t* buffer,
                         iree_device_size_t offset = 0) {
    const iree_hal_buffer_binding_t binding = {buffer, offset, kResultLength};
    return iree_hal_command_buffer_validate_submission(
        &command_buffer_.base, iree_hal_buffer_binding_table_t{1, &binding});
  }

  alignas(64) uint8_t storage_[256] = {};
  // Backs the wrapped host buffer above.
  iree_hal_buffer_t* buffer_ = nullptr;
  // Owner of both families.
  iree_hal_device_t* device_ = nullptr;
  // Family advertising captures, and one that does not.
  const iree_hal_queue_family_t* family_ = nullptr;
  const iree_hal_queue_family_t* plain_family_ = nullptr;
  const iree_hal_capture_set_counter_t counter_ = {7, 0, 2};
  iree_hal_capture_set_vtable_t capture_set_vtable_ = {};
  TestCaptureSet capture_set_ = {};
  std::vector<uint8_t> validation_storage_;
  iree_hal_command_buffer_vtable_t command_buffer_vtable_ = {};
  TestCommandBuffer command_buffer_ = {};
};

TEST_F(CaptureTest, RecordsConsecutiveIntervals) {
  for (iree_device_size_t offset : {0, 64, 128}) {
    IREE_ASSERT_OK(
        Begin(iree_hal_make_buffer_ref(buffer_, offset, kResultLength)));
    IREE_ASSERT_OK(End());
  }
  IREE_ASSERT_OK(iree_hal_command_buffer_end(&command_buffer_.base));
  EXPECT_EQ(command_buffer_.begin_count, 3u);
  EXPECT_EQ(command_buffer_.end_count, 3u);
}

TEST_F(CaptureTest, RejectsUnpairedIntervals) {
  const auto target = iree_hal_make_buffer_ref(buffer_, 0, kResultLength);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION, End());
  IREE_ASSERT_OK(Begin(target));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION, Begin(target));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION,
                        iree_hal_command_buffer_end(&command_buffer_.base));
  IREE_ASSERT_OK(End());
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION, End());
  IREE_EXPECT_OK(iree_hal_command_buffer_end(&command_buffer_.base));
  EXPECT_EQ(command_buffer_.begin_count, 1u);
  EXPECT_EQ(command_buffer_.end_count, 1u);
}

TEST_F(CaptureTest, FailedBeginLeavesNoIntervalOpen) {
  const auto target = iree_hal_make_buffer_ref(buffer_, 0, kResultLength);
  command_buffer_.next_status = iree_make_status(IREE_STATUS_ABORTED);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_ABORTED, Begin(target));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION, End());
  IREE_ASSERT_OK(Begin(target));
  command_buffer_.next_status = iree_make_status(IREE_STATUS_ABORTED);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_ABORTED, End());
  IREE_EXPECT_OK(End());
}

TEST_F(CaptureTest, RejectsUnusableTargets) {
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      Begin(iree_hal_make_buffer_ref(buffer_, 0, kResultLength - 8)));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      Begin(iree_hal_make_buffer_ref(buffer_, 8, kResultLength)));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      Begin(iree_hal_make_buffer_ref(buffer_, 208, kResultLength)));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      Begin(iree_hal_make_buffer_ref(buffer_, 0, kResultLength),
            IREE_HAL_CAPTURE_FLAG_OPTIONAL_TARGET));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      Begin(iree_hal_make_buffer_ref(buffer_, 0, kResultLength), 1u << 31));
  iree_hal_buffer_t* device_only = Wrap(IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_PERMISSION_DENIED,
      Begin(iree_hal_make_buffer_ref(device_only, 0, kResultLength)));
  iree_hal_buffer_release(device_only);
  EXPECT_EQ(command_buffer_.begin_count, 0u);
}

TEST_F(CaptureTest, RejectsAnotherFamilysCommandBuffer) {
  iree_hal_command_buffer_release(&command_buffer_.base);
  Open(plain_family_);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      Begin(iree_hal_make_buffer_ref(buffer_, 0, kResultLength)));
}

TEST_F(CaptureTest, RequiredTargetMustBeBound) {
  IREE_ASSERT_OK(Begin(iree_hal_make_indirect_buffer_ref(0, 0, kResultLength)));
  IREE_ASSERT_OK(End());
  IREE_ASSERT_OK(iree_hal_command_buffer_end(&command_buffer_.base));
  IREE_EXPECT_OK(Validate(buffer_));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Validate(nullptr));
}

TEST_F(CaptureTest, OptionalTargetMayBeUnbound) {
  const auto target = iree_hal_make_indirect_buffer_ref(0, 0, kResultLength);
  for (int i = 0; i < 2; ++i) {
    IREE_ASSERT_OK(Begin(target, IREE_HAL_CAPTURE_FLAG_OPTIONAL_TARGET));
    IREE_ASSERT_OK(End());
  }
  IREE_ASSERT_OK(iree_hal_command_buffer_end(&command_buffer_.base));
  IREE_EXPECT_OK(Validate(nullptr));
  IREE_EXPECT_OK(Validate(buffer_));
  // A bound target still meets every requirement.
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Validate(buffer_, 8));
}

TEST_F(CaptureTest, AnotherUseMakesAnOptionalSlotRequired) {
  const auto target = iree_hal_make_indirect_buffer_ref(0, 0, kResultLength);
  const uint32_t pattern = 0;
  for (const bool fill_first : {false, true}) {
    SCOPED_TRACE(fill_first);
    iree_hal_command_buffer_release(&command_buffer_.base);
    Open(family_);
    if (fill_first) {
      IREE_ASSERT_OK(iree_hal_command_buffer_fill_buffer_linear(
          &command_buffer_.base, target, &pattern, sizeof(pattern), 0));
    }
    IREE_ASSERT_OK(Begin(target, IREE_HAL_CAPTURE_FLAG_OPTIONAL_TARGET));
    IREE_ASSERT_OK(End());
    if (!fill_first) {
      IREE_ASSERT_OK(iree_hal_command_buffer_fill_buffer_linear(
          &command_buffer_.base, target, &pattern, sizeof(pattern), 0));
    }
    IREE_ASSERT_OK(iree_hal_command_buffer_end(&command_buffer_.base));
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Validate(nullptr));
    IREE_EXPECT_OK(Validate(buffer_));
  }
}

TEST_F(CaptureTest, DecodeChecksStorageBeforeTheImplementation) {
  alignas(8) uint8_t result[kResultLength + 8] = {};
  const uint64_t expected[2] = {3, 5};
  std::memcpy(result, expected, sizeof(expected));
  iree_hal_capture_value_t values[2] = {};
  iree_hal_capture_result_flags_t flags = UINT32_MAX;
  IREE_ASSERT_OK(iree_hal_capture_set_decode(
      &capture_set_.base, iree_make_const_byte_span(result, kResultLength), 2,
      values, &flags));
  EXPECT_EQ(flags, 0u);
  EXPECT_EQ(values[0].u64, 3u);
  EXPECT_EQ(values[1].u64, 5u);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_capture_set_decode(
          &capture_set_.base,
          iree_make_const_byte_span(result, kResultLength - 1), 2, values,
          &flags));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_capture_set_decode(
          &capture_set_.base,
          iree_make_const_byte_span(result + 4, kResultLength), 2, values,
          &flags));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      iree_hal_capture_set_decode(
          &capture_set_.base, iree_make_const_byte_span(result, kResultLength),
          1, values, &flags));
}

TEST_F(CaptureTest, EachKindHasItsOwnDecoder) {
  alignas(8) uint8_t bytes[kResultLength + 8] = {};
  const auto result = iree_make_const_byte_span(bytes, kResultLength);
  iree_hal_capture_trace_partition_t partitions[2] = {};
  iree_hal_capture_result_flags_t flags = UINT32_MAX;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_hal_capture_set_decode_trace(
                            &capture_set_.base, result, 2, partitions, &flags));

  iree_hal_capture_set_vtable_t vtable = {};
  vtable.destroy = capture_set_vtable_.destroy;
  vtable.decode_trace = [](const iree_hal_capture_set_t*,
                           iree_const_byte_span_t,
                           iree_hal_capture_trace_partition_t* out_partitions,
                           iree_hal_capture_result_flags_t* out_flags) {
    out_partitions[1].length = 24;
    *out_flags = IREE_HAL_CAPTURE_RESULT_FLAG_CONTENDED;
    return iree_ok_status();
  };
  const iree_hal_capture_set_info_t info = {
      .kind = IREE_HAL_CAPTURE_KIND_EXECUTION_TRACE,
      .trace = {.format = IREE_SV("test"), .partition_count = 2},
      .result_length = kResultLength,
      .result_alignment = kResultAlignment,
  };
  TestCaptureSet trace = {};
  iree_hal_capture_set_initialize(family_, &info, &vtable, &trace.base);
  IREE_ASSERT_OK(iree_hal_capture_set_decode_trace(&trace.base, result, 2,
                                                   partitions, &flags));
  EXPECT_EQ(flags, uint32_t{IREE_HAL_CAPTURE_RESULT_FLAG_CONTENDED});
  EXPECT_EQ(partitions[1].length, 24u);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        iree_hal_capture_set_decode_trace(
                            &trace.base, result, 1, partitions, &flags));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_capture_set_decode_trace(
          &trace.base, iree_make_const_byte_span(bytes, kResultLength + 8), 2,
          partitions, &flags));
  iree_hal_capture_value_t value = {};
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_capture_set_decode(&trace.base, result, 1, &value, &flags));
  iree_hal_capture_set_release(&trace.base);
  EXPECT_TRUE(trace.destroyed);
}

TEST_F(CaptureTest, ReferencesKeepTheSetAlive) {
  iree_hal_capture_set_retain(&capture_set_.base);
  iree_hal_capture_set_release(&capture_set_.base);
  EXPECT_FALSE(capture_set_.destroyed);
  iree_hal_capture_set_release(&capture_set_.base);
  EXPECT_TRUE(capture_set_.destroyed);
}

TEST_F(CaptureTest, CreationRequiresSupportAndADistinctSelection) {
  const iree_hal_capture_counter_id_t ids[] = {1, 2, 1};
  iree_hal_capture_set_params_t params = {
      .counter_count = 2,
      .counter_ids = ids,
  };
  iree_hal_capture_set_t* capture_set = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_UNIMPLEMENTED,
      iree_hal_capture_set_create(plain_family_, &params, &capture_set));
  // The mock forwards a family specification without implementing captures.
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_UNIMPLEMENTED,
      iree_hal_capture_set_create(family_, &params, &capture_set));
  iree_host_size_t count = 1;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_UNIMPLEMENTED,
      iree_hal_capture_query_counters(family_, 0, nullptr, &count));
  EXPECT_EQ(count, 0u);
  params.counter_count = 3;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_capture_set_create(family_, &params, &capture_set));
  params.counter_count = 0;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_capture_set_create(family_, &params, &capture_set));
  params.counter_count = 1;
  params.flags = 1u << 31;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_capture_set_create(family_, &params, &capture_set));
  EXPECT_EQ(capture_set, nullptr);
}

TEST_F(CaptureTest, CreationKeepsKindsApart) {
  const iree_hal_capture_counter_id_t id = 1;
  const iree_string_pair_t selection = iree_make_cstring_pair("unit", "0");
  iree_hal_capture_set_t* capture_set = nullptr;
  const auto create = [&](const iree_hal_capture_set_params_t& params) {
    return iree_hal_capture_set_create(family_, &params, &capture_set);
  };
  // Valid parameters reach the mock, which implements no captures.
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_UNIMPLEMENTED,
      create({.kind = IREE_HAL_CAPTURE_KIND_EXECUTION_TRACE,
              .trace = {.partition_length = 4096,
                        .selections = {.count = 1, .pairs = &selection}}}));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        create({.kind = IREE_HAL_CAPTURE_KIND_EXECUTION_TRACE,
                                .counter_count = 1,
                                .counter_ids = &id}));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        create({.counter_count = 1,
                                .counter_ids = &id,
                                .trace = {.partition_length = 4096}}));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, create({.kind = 2}));
  EXPECT_EQ(capture_set, nullptr);
}

TEST(CaptureCounterTest, FindPrefersNativeNamesAndVerifiedCounters) {
  auto counter = [](const char* name, iree_hal_capture_metric_t metric,
                    bool verified) {
    iree_hal_capture_counter_info_t info = {};
    info.name = iree_make_cstring_view(name);
    info.metric = metric;
    info.flags = verified ? IREE_HAL_CAPTURE_COUNTER_FLAG_VERIFIED
                          : IREE_HAL_CAPTURE_COUNTER_FLAG_NONE;
    return info;
  };
  const iree_hal_capture_counter_info_t counters[] = {
      counter("waves_a", IREE_HAL_CAPTURE_METRIC_SUBGROUPS, false),
      counter("waves_b", IREE_HAL_CAPTURE_METRIC_SUBGROUPS, true),
      counter("waves_c", IREE_HAL_CAPTURE_METRIC_SUBGROUPS, true),
      counter("items_a", IREE_HAL_CAPTURE_METRIC_WORKITEMS, false),
      counter("items_b", IREE_HAL_CAPTURE_METRIC_WORKITEMS, false),
      counter("", IREE_HAL_CAPTURE_METRIC_NATIVE, true),
      counter("instructions", IREE_HAL_CAPTURE_METRIC_NATIVE, false),
      counter("all", IREE_HAL_CAPTURE_METRIC_INSTRUCTIONS, true),
  };
  auto find = [&](const char* name) {
    return iree_hal_capture_find_counter(IREE_ARRAYSIZE(counters), counters,
                                         iree_make_cstring_view(name));
  };
  EXPECT_EQ(find("waves_a"), &counters[0]);
  EXPECT_EQ(find("subgroups"), &counters[1]);
  EXPECT_EQ(find("workitems"), &counters[3]);
  EXPECT_EQ(find("instructions"), &counters[6]);
  EXPECT_EQ(find("scalar-instructions"), nullptr);
  EXPECT_EQ(find(""), nullptr);
  EXPECT_EQ(iree_hal_capture_find_counter(0, nullptr, IREE_SV("subgroups")),
            nullptr);
}

TEST(CaptureSpecTest, CapturesRequireTheDispatchRole) {
  iree_hal_queue_family_spec_t family =
      MakeFamily(IREE_HAL_QUEUE_FAMILY_SPEC_FLAG_COMMAND_CAPTURES);
  family.role_flags = IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER;
  iree_hal_device_queue_spec_t queues = {
      .family_count = 1,
      .families = &family,
  };
  iree_hal_device_spec_params_t params = {.queues = &queues};
  iree_hal_device_spec_t* spec = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_device_spec_create(&params, iree_allocator_system(), &spec));
}

}  // namespace
