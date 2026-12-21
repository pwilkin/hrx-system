// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef AMDF_SRC_GPU_COUNTER_LAYOUT_H_
#define AMDF_SRC_GPU_COUNTER_LAYOUT_H_

#include "amdf/gpu_profiling.h"
#include "libamdf/src/gpu/umd/profiling.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// GFX IP version selecting a counter register table.
typedef struct amdf_gpu_counter_target_t {
  // GFX IP major version.
  uint32_t major;
  // GFX IP minor version.
  uint32_t minor;
  // GFX IP stepping.
  uint32_t stepping;
} amdf_gpu_counter_target_t;

// Lists the target's counters with instance counts from `topology`. Capacity
// semantics follow amdf_gpu_profiling_api_t::device_enumerate_counters.
amdf_status_t amdf_gpu_counter_catalog_enumerate(
    amdf_gpu_counter_target_t target,
    const amdf_gpu_umd_shader_topology_t* topology, uint32_t capacity,
    amdf_gpu_counter_info_t* out_infos, uint32_t* out_count);

// Plans one selection. The caller has validated `out_layout`'s header, which is
// preserved; failure leaves the record unchanged.
amdf_status_t amdf_gpu_counter_layout_initialize(
    amdf_gpu_counter_target_t target,
    const amdf_gpu_umd_shader_topology_t* topology, uint32_t counter_count,
    const amdf_gpu_counter_id_t* counter_ids,
    amdf_gpu_counter_layout_t* out_layout);

amdf_status_t AMDF_CALL amdf_gpu_counter_layout_encode(
    const amdf_gpu_counter_layout_t* layout,
    amdf_gpu_counter_sequence_t sequence, uint64_t address,
    uint32_t word_capacity, uint32_t* out_words);

amdf_status_t AMDF_CALL amdf_gpu_counter_layout_query_relocations(
    const amdf_gpu_counter_layout_t* layout,
    amdf_gpu_counter_sequence_t sequence, uint32_t capacity,
    amdf_gpu_counter_relocation_t* out_relocations);

amdf_status_t AMDF_CALL amdf_gpu_counter_layout_decode(
    const amdf_gpu_counter_layout_t* layout, const void* state,
    const void* begin_sample, const void* end_sample, uint32_t value_capacity,
    uint64_t* out_values, amdf_gpu_counter_decode_flags_t* out_flags);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // AMDF_SRC_GPU_COUNTER_LAYOUT_H_
