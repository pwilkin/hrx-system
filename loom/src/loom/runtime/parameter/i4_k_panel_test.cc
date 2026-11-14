// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/parameter/i4_k_panel.h"

#include <cstring>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/runtime/parameter/i8_panel.h"

namespace {

TEST(I4KPanelTest, AllMetadataAndCodesRoundTripAcrossTiles) {
  constexpr uint32_t n = 256, k = 512;
  const size_t bytes = size_t(n) * k / 256 * 144;
  std::vector<uint8_t> raw(bytes), packed(bytes), restored(bytes);
  uint32_t random = 1;
  for (auto& value : raw) {
    random = random * 1664525u + 1013904223u;
    value = random >> 24;
  }
  IREE_ASSERT_OK(loom_runtime_i4_k_panel_pack(
      iree_make_const_byte_span(raw.data(), bytes), n, k,
      iree_make_byte_span(packed.data(), bytes)));
  IREE_ASSERT_OK(loom_runtime_i4_k_panel_unpack(
      iree_make_const_byte_span(packed.data(), bytes), n, k,
      iree_make_byte_span(restored.data(), bytes)));
  EXPECT_EQ(raw, restored);
  EXPECT_EQ(bytes * 8, size_t(n) * k * 9 / 2);
}

TEST(I4KPanelTest, ExpandedLanesMatchMmaOrderAndFp16DecodedValues) {
  constexpr uint32_t n = 128, k = 256;
  std::vector<uint8_t> raw(n * 144), packed(raw.size()), restored(raw.size());
  for (uint32_t row = 0; row < n; ++row) {
    uint8_t* b = raw.data() + row * 144;
    b[0] = 0;
    b[1] = 0x38;  // d = 0.5
    b[2] = 0;
    b[3] = 0x34;  // dmin = 0.25
    for (unsigned i = 4; i < 16; ++i) {
      b[i] = row + 13 * i;
    }
    for (unsigned c = 0; c < k; ++c) {
      unsigned g = c / 32;
      b[16 + g / 2 * 32 + c % 32] |= ((row + 3 * c) & 15) << (g % 2 * 4);
    }
  }
  IREE_ASSERT_OK(loom_runtime_i4_k_panel_pack(
      iree_make_const_byte_span(raw.data(), raw.size()), n, k,
      iree_make_byte_span(packed.data(), packed.size())));
  size_t lane = 0;
  for (unsigned nr = 0; nr < n; nr += 8) {
    for (unsigned kc = 0; kc < k; kc += 8) {
      for (unsigned c = 0; c < 8; ++c) {
        for (unsigned r = 0; r < 8; ++r, ++lane) {
          unsigned code = (packed[2048 + lane / 2] >> (lane % 2 * 4)) & 15;
          EXPECT_EQ(code, (nr + r + 3 * (kc + c)) & 15);
        }
      }
    }
  }
  EXPECT_EQ(0, memcmp(raw.data(), packed.data(), 16));
  IREE_ASSERT_OK(loom_runtime_i4_k_panel_unpack(
      iree_make_const_byte_span(packed.data(), packed.size()), n, k,
      iree_make_byte_span(restored.data(), restored.size())));
  std::vector<float> before(n * k), after(n * k);
  IREE_ASSERT_OK(loom_runtime_i8_panel_decode(
      12, iree_make_const_byte_span(raw.data(), raw.size()), n, before.data()));
  IREE_ASSERT_OK(loom_runtime_i8_panel_decode(
      12, iree_make_const_byte_span(restored.data(), restored.size()), n,
      after.data()));
  EXPECT_EQ(0,
            memcmp(before.data(), after.data(), before.size() * sizeof(float)));
}

TEST(I4KPanelTest, RejectsInvalidGeometryAndTruncatedBuffers) {
  std::vector<uint8_t> bytes(18432);
  auto source = iree_make_const_byte_span(bytes.data(), bytes.size());
  auto target = iree_make_byte_span(bytes.data(), bytes.size() - 1);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_runtime_i4_k_panel_pack(source, 128, 256, target));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_runtime_i4_k_panel_pack(source, 128, 128, target));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_runtime_i4_k_panel_unpack(source, 127, 256, target));
}

TEST(I4KPanelTest, RawNibbleMmaCannotUseOneFullKColumnScale) {
  std::vector<uint8_t> raw(144, 0);
  raw[1] = 0x3c;  // d = 1
  raw[4] = 1;
  raw[5] = 2;
  raw[16] = 0x11;
  float decoded[256];
  IREE_ASSERT_OK(loom_runtime_i8_panel_decode(
      12, iree_make_const_byte_span(raw.data(), raw.size()), 1, decoded));
  EXPECT_EQ(decoded[0], 1.0f);
  EXPECT_EQ(decoded[32], 2.0f);
  EXPECT_NE(decoded[0], decoded[32]);
  EXPECT_EQ(raw[16] & 15, raw[16] >> 4);
}

}  // namespace
