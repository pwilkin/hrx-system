// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/request_counters.h"

#include <string>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

using ::iree::Status;
using ::iree::StatusCode;
using ::iree::testing::status::StatusIs;

std::string View(iree_string_view_t value) {
  return std::string(value.data, value.size);
}

TEST(CounterSelectionTest, ParsesPhaseAndNames) {
  loom_serve_text_counter_selection_t selection;
  IREE_ASSERT_OK(loom_serve_text_counter_selection_parse(
      IREE_SV("prefill=subgroups"), &selection));
  EXPECT_TRUE(selection.prefill);
  ASSERT_EQ(selection.name_count, 1);
  EXPECT_EQ(View(selection.names[0]), "subgroups");

  IREE_ASSERT_OK(loom_serve_text_counter_selection_parse(
      IREE_SV(" decode = SQ_WAVES , SQ_BUSY_CYCLES "), &selection));
  EXPECT_FALSE(selection.prefill);
  ASSERT_EQ(selection.name_count, 2);
  EXPECT_EQ(View(selection.names[0]), "SQ_WAVES");
  EXPECT_EQ(View(selection.names[1]), "SQ_BUSY_CYCLES");
}

TEST(CounterSelectionTest, RejectsMalformedText) {
  for (const char* text :
       {"", "prefill", "=subgroups", "warmup=subgroups", "decode=", "decode=a,",
        "decode=,a", "decode=a,,b"}) {
    loom_serve_text_counter_selection_t selection;
    EXPECT_THAT(Status(loom_serve_text_counter_selection_parse(
                    iree_make_cstring_view(text), &selection)),
                StatusIs(StatusCode::kInvalidArgument))
        << text;
  }
}

TEST(CounterSelectionTest, BoundsTheNumberOfNames) {
  std::string text = "decode=c0";
  for (int i = 1; i < LOOM_COUNTER_CAPTURE_MAX_COUNTERS; ++i) {
    text += ",c" + std::to_string(i);
  }
  loom_serve_text_counter_selection_t selection;
  IREE_ASSERT_OK(loom_serve_text_counter_selection_parse(
      iree_make_string_view(text.data(), text.size()), &selection));
  EXPECT_EQ(selection.name_count, LOOM_COUNTER_CAPTURE_MAX_COUNTERS);
  text += ",one_more";
  EXPECT_THAT(Status(loom_serve_text_counter_selection_parse(
                  iree_make_string_view(text.data(), text.size()), &selection)),
              StatusIs(StatusCode::kInvalidArgument));
}

class HardwareCountersResponseTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_string_builder_initialize(iree_allocator_system(), &output_);
  }
  void TearDown() override { iree_string_builder_deinitialize(&output_); }

  std::string Write(const loom_serve_text_hardware_counters_t* counters) {
    iree_string_builder_reset(&output_);
    loom_serve_text_response_t response = {};
    response.hardware_counters = counters;
    IREE_EXPECT_OK(
        loom_serve_text_response_hardware_counters(&response, &output_));
    return View(iree_string_builder_view(&output_));
  }

  iree_string_builder_t output_;
};

TEST_F(HardwareCountersResponseTest, OmitsTheFieldWithoutSelection) {
  EXPECT_EQ(Write(nullptr), "");
}

TEST_F(HardwareCountersResponseTest, ReportsAPhaseThatNeverRan) {
  loom_serve_text_hardware_counters_t counters = {};
  counters.prefill = true;
  EXPECT_EQ(Write(&counters),
            R"(,"hardware_counters":{"phase":"prefill","epochs":0,)"
            R"("submissions":0,"skipped_submissions":0,"counters":[],)"
            R"("warnings":[]})");
}

TEST_F(HardwareCountersResponseTest, NamesEverythingThatIsMissingOrExtra) {
  loom_serve_text_hardware_counters_t counters = {};
  counters.epoch_count = 3;
  counters.skipped_submission_count = 2;
  counters.shared_epochs = true;
  counters.mixed_phases = true;
  counters.failure = IREE_STATUS_DATA_LOSS;
  counters.result.interval_count = 7;
  counters.result.contended = true;
  EXPECT_EQ(Write(&counters),
            R"(,"hardware_counters":{"phase":"decode","epochs":3,)"
            R"("submissions":7,"skipped_submissions":2,)"
            R"("failure":"DATA_LOSS","counters":[],)"
            R"("warnings":["incomplete","shared_epochs","mixed_phases",)"
            R"("contended"]})");
}

}  // namespace
