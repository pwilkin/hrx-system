// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef AMDF_SRC_GPU_TRACE_LAYOUT_H_
#define AMDF_SRC_GPU_TRACE_LAYOUT_H_

#include "amdf/gpu_profiling.h"
#include "libamdf/src/gpu/counter_layout.h"
#include "libamdf/src/gpu/umd/profiling.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Plans one trace. The caller has validated both headers; `out_layout`'s is
// preserved and failure leaves the record unchanged.
amdf_status_t amdf_gpu_trace_layout_initialize(
    amdf_gpu_counter_target_t target,
    const amdf_gpu_umd_shader_topology_t* topology,
    const amdf_gpu_trace_selection_t* selection,
    amdf_gpu_trace_layout_t* out_layout);

amdf_status_t AMDF_CALL amdf_gpu_trace_layout_encode(
    const amdf_gpu_trace_layout_t* layout, amdf_gpu_trace_sequence_t sequence,
    uint64_t address, uint32_t word_capacity, uint32_t* out_words);

amdf_status_t AMDF_CALL amdf_gpu_trace_layout_query_relocations(
    const amdf_gpu_trace_layout_t* layout, amdf_gpu_trace_sequence_t sequence,
    uint32_t capacity, amdf_gpu_trace_relocation_t* out_relocations);

amdf_status_t AMDF_CALL amdf_gpu_trace_layout_decode(
    const amdf_gpu_trace_layout_t* layout, uint64_t address,
    const void* storage, uint32_t result_capacity,
    amdf_gpu_trace_result_t* out_results);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // AMDF_SRC_GPU_TRACE_LAYOUT_H_
