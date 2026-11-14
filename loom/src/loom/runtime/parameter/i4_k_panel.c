// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/parameter/i4_k_panel.h"

#include <string.h>

static iree_status_t panel_permute(iree_const_byte_span_t source, uint32_t n,
                                   uint32_t k, iree_byte_span_t destination,
                                   bool unpack) {
  uint64_t bytes = (uint64_t)n * (k / 256) * 144;
  if (!n || !k || n % 128 || k % 256 || source.data_length != bytes ||
      destination.data_length != bytes) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "i4-k-panel requires N128/K256 tiles and exact "
                            "144-byte Q4_K blocks");
  }
  memset(destination.data, 0, destination.data_length);
  for (uint32_t row = 0; row < n; ++row) {
    for (uint32_t kb = 0; kb < k / 256; ++kb) {
      uint64_t raw = ((uint64_t)row * (k / 256) + kb) * 144;
      uint64_t tile = ((uint64_t)(row / 128) * (k / 256) + kb) * 18432;
      uint64_t metadata = tile + (row % 128) * 16;
      memcpy(destination.data + (unpack ? raw : metadata),
             source.data + (unpack ? metadata : raw), 16);
      for (uint32_t c = 0; c < 256; ++c) {
        uint32_t g = c / 32;
        uint64_t ri = raw + 16 + (g / 2) * 32 + c % 32;
        uint32_t rs = (g % 2) * 4;
        uint32_t lane =
            ((row % 128) / 8) * 2048 + (c / 8) * 64 + (c % 8) * 8 + row % 8;
        uint64_t pi = tile + 2048 + lane / 2;
        uint32_t ps = (lane % 2) * 4;
        if (unpack) {
          destination.data[ri] |= ((source.data[pi] >> ps) & 15) << rs;
        } else {
          destination.data[pi] |= ((source.data[ri] >> rs) & 15) << ps;
        }
      }
    }
  }
  return iree_ok_status();
}

iree_status_t loom_runtime_i4_k_panel_pack(iree_const_byte_span_t blocks,
                                           uint32_t n, uint32_t k,
                                           iree_byte_span_t panels) {
  return panel_permute(blocks, n, k, panels, false);
}

iree_status_t loom_runtime_i4_k_panel_unpack(iree_const_byte_span_t panels,
                                             uint32_t n, uint32_t k,
                                             iree_byte_span_t blocks) {
  return panel_permute(panels, n, k, blocks, true);
}
