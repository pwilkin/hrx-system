// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cstdlib>
#include <string>

#include "loom/serve/service/text/request_counters.h"
#include "loom/serve/service/text/service_test_fixture.h"

namespace {

using loom_serve::testing::text::Oracle;
using loom_serve::testing::text::SourceTextServiceTest;

TEST_F(SourceTextServiceTest, CountersRequireTheServerOption) {
  Start();
  const auto rejected = Read(Send(Request(Message("user", "abxa"), 4),
                                  "X-Loom-Counters: prefill=subgroups\r\n"));
  EXPECT_EQ(rejected.find("HTTP/1.1 403"), 0u) << rejected;
  EXPECT_NE(rejected.find("--request_counters"), std::string::npos) << rejected;
  EXPECT_EQ(Content(Read(Send(Request(Message("user", "abxa"), 4)))),
            Oracle::Complete("abxa", 4));
}

class CountedTextServiceTest : public SourceTextServiceTest {
 protected:
  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = SourceTextServiceTest::ServiceOptions();
    options.request_counters = true;
    return options;
  }

  // Whether the model's queue can count anything.
  bool HasCounters() {
    iree_host_size_t count = 0;
    iree_status_t status = iree_hal_capture_query_counters(
        loom_serve_text_model_dispatch_family(model_), 0, nullptr, &count);
    const bool has_counters = iree_status_is_out_of_range(status);
    iree_status_free(status);
    return has_counters;
  }

  // Returns the hardware_counters object of a response.
  static std::string Counters(const std::string& response) {
    const std::string marker = "\"hardware_counters\":";
    const size_t begin = response.find(marker);
    EXPECT_NE(begin, std::string::npos) << response;
    if (begin == std::string::npos) {
      return {};
    }
    EXPECT_EQ(response.find(marker, begin + 1), std::string::npos) << response;
    size_t end = begin + marker.size();
    int depth = 0;
    do {
      depth += response[end] == '{';
      depth -= response[end] == '}';
      ++end;
    } while (depth && end < response.size());
    return response.substr(begin + marker.size(), end - begin - marker.size());
  }

  static uint64_t Number(const std::string& json, const std::string& name) {
    const std::string marker = "\"" + name + "\":";
    const size_t begin = json.find(marker);
    EXPECT_NE(begin, std::string::npos) << name << " in " << json;
    return begin == std::string::npos
               ? 0
               : std::strtoull(json.c_str() + begin + marker.size(), nullptr,
                               10);
  }
};

TEST_F(CountedTextServiceTest, RejectsMalformedSelections) {
  Start();
  for (const char* selection : {"prefill", "warmup=subgroups", "decode="}) {
    const auto rejected =
        Read(Send(Request(Message("user", "abxa"), 4),
                  std::string("X-Loom-Counters: ") + selection + "\r\n"));
    EXPECT_EQ(rejected.find("HTTP/1.1 400"), 0u) << rejected;
  }
  EXPECT_EQ(Content(Read(Send(Request(Message("user", "abxa"), 4)))),
            Oracle::Complete("abxa", 4));
}

TEST_F(CountedTextServiceTest, ReportsADeviceWithoutCounters) {
  if (HasCounters()) {
    GTEST_SKIP() << "the device has counters";
  }
  Start();
  const auto rejected = Read(Send(Request(Message("user", "abxa"), 4),
                                  "X-Loom-Counters: prefill=subgroups\r\n"));
  EXPECT_EQ(rejected.find("HTTP/1.1 501"), 0u) << rejected;
  EXPECT_EQ(Content(Read(Send(Request(Message("user", "abxa"), 4)))),
            Oracle::Complete("abxa", 4));
}

TEST_F(CountedTextServiceTest, RejectsUnknownCounters) {
  if (!HasCounters()) {
    GTEST_SKIP() << "the device has no counters";
  }
  Start();
  const auto rejected = Read(Send(Request(Message("user", "abxa"), 4),
                                  "X-Loom-Counters: decode=no_such_event\r\n"));
  EXPECT_EQ(rejected.find("HTTP/1.1 400"), 0u) << rejected;
  EXPECT_NE(rejected.find("no_such_event"), std::string::npos) << rejected;
}

TEST_F(CountedTextServiceTest, CountsOnlyTheSelectedPhase) {
  if (!HasCounters()) {
    GTEST_SKIP() << "the device has no counters";
  }
  Start(/*chunk_size=*/3);
  // Seven prompt tokens take three epochs; five outputs take four more.
  const std::string prompt = "abxabba";
  const std::string expected = Oracle::Complete(prompt, 5);
  for (const bool prefill : {true, false}) {
    const std::string phase = prefill ? "prefill" : "decode";
    SCOPED_TRACE(phase);
    const auto response =
        Read(Send(Request(Message("user", prompt), 5),
                  "X-Loom-Counters: " + phase + "=subgroups\r\n"));
    EXPECT_EQ(Content(response), expected);
    const std::string counters = Counters(response);
    EXPECT_NE(counters.find("\"phase\":\"" + phase + "\""), std::string::npos)
        << counters;
    EXPECT_GT(Number(counters, "epochs"), 0u) << counters;
    EXPECT_GE(Number(counters, "submissions"), Number(counters, "epochs"))
        << counters;
    EXPECT_EQ(Number(counters, "skipped_submissions"), 0u) << counters;
    EXPECT_GT(Number(counters, "total"), 0u) << counters;
    EXPECT_EQ(counters.find("incomplete"), std::string::npos) << counters;
    EXPECT_EQ(counters.find("shared_epochs"), std::string::npos) << counters;
  }
  // The ordinary recordings are back in place and report nothing.
  const auto plain = Read(Send(Request(Message("user", prompt), 5)));
  EXPECT_EQ(Content(plain), expected);
  EXPECT_EQ(plain.find("hardware_counters"), std::string::npos) << plain;
}

TEST_F(CountedTextServiceTest, IsolatedRowsAreCountedSeparately) {
  if (!HasCounters()) {
    GTEST_SKIP() << "the device has no counters";
  }
  Start(/*chunk_size=*/3, LOOM_SERVICE_TEXT_SCHEDULE_ISOLATED);
  const int first = Send(Request(Message("user", "abxa"), 4),
                         "X-Loom-Session: first\r\n"
                         "X-Loom-Counters: decode=subgroups\r\n");
  const int second =
      Send(Request(Message("user", "xab"), 4), "X-Loom-Session: second\r\n");
  const auto counted = Read(first);
  EXPECT_EQ(Content(counted), Oracle::Complete("abxa", 4));
  EXPECT_EQ(Content(Read(second)), Oracle::Complete("xab", 4));
  const std::string counters = Counters(counted);
  EXPECT_GT(Number(counters, "total"), 0u) << counters;
  EXPECT_EQ(Number(counters, "skipped_submissions"), 0u) << counters;
  EXPECT_EQ(counters.find("shared_epochs"), std::string::npos) << counters;
}

}  // namespace
