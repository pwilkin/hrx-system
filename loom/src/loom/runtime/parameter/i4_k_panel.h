// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_PARAMETER_I4_K_PANEL_H_
#define LOOM_RUNTIME_PARAMETER_I4_K_PANEL_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Q4_K panels preserve all 144 bytes per 256 weights (4.5 bits/weight).
// Each N128/K256 tile holds 128 original 16-byte metadata records followed by
// 16384 code bytes. Expanded codes use N8/K8 MMA fragment order, consecutive
// lanes in the low then high nibble. Metadata row order is unchanged. No float
// decoding or requantization occurs. Source and destination must not overlap.
iree_status_t loom_runtime_i4_k_panel_pack(iree_const_byte_span_t blocks,
                                           uint32_t n, uint32_t k,
                                           iree_byte_span_t panels);

// Inverse permutation, including unused/dead codes and original FP16 bits.
iree_status_t loom_runtime_i4_k_panel_unpack(iree_const_byte_span_t panels,
                                             uint32_t n, uint32_t k,
                                             iree_byte_span_t blocks);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_PARAMETER_I4_K_PANEL_H_
