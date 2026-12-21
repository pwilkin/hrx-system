// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_AMD_GPU_QUEUE_PM4_CAPTURE_H_
#define IREE_HAL_DRIVER_AMD_GPU_QUEUE_PM4_CAPTURE_H_

#include "amdf/gpu_profiling.h"
#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Alignment of one interval's result record.
#define IREE_HAL_AMD_GPU_PM4_CAPTURE_RESULT_ALIGNMENT 16

// Indivisible packets that open or close one counter interval.
//
// The words are encoded against result address zero. A user adds the result's
// address to each DWORD pair named by |fixups|. Replacing the first DWORD with
// |skip_header| turns the whole sequence into one NOP; |words[0]| restores it.
typedef struct iree_hal_amd_gpu_pm4_capture_sequence_t {
  // Packet words, owned by the program.
  const uint32_t* words;
  // Address pairs in ascending order, with offsets into the result record.
  const amdf_gpu_counter_relocation_t* fixups;
  // Number of packet words.
  uint32_t word_count;
  // Number of address pairs.
  uint32_t fixup_count;
  // NOP header covering all of |words|.
  uint32_t skip_header;
} iree_hal_amd_gpu_pm4_capture_sequence_t;

// Immutable packets and result layout of one counter selection.
//
// libamdf supplies the counter packets. This program adds what a HAL result
// needs around them: a completion signature, and an ownership word shared by
// all intervals of a device. An interval stores its result address in that word
// while it counts. It records the word before taking it and before giving it
// up, so decoding can report another interval that ran at the same time.
// Overlap is reported and not prevented: a queue never waits for another.
typedef struct iree_hal_amd_gpu_pm4_capture_program_t {
  // Allocator owning this object and its trailing arrays.
  iree_allocator_t host_allocator;
  // Borrowed table, valid while the provider is loaded.
  const amdf_gpu_profiling_api_t* api;
  // Native plan the packets and samples follow.
  amdf_gpu_counter_layout_t layout;
  // Waits for earlier compute work and starts counting.
  iree_hal_amd_gpu_pm4_capture_sequence_t begin;
  // Waits for the measured compute work, samples and stops counting.
  iree_hal_amd_gpu_pm4_capture_sequence_t end;
  // Nonzero value identifying a complete result of an equal selection.
  uint32_t signature;
  // Bytes of one result record.
  uint32_t result_length;
} iree_hal_amd_gpu_pm4_capture_program_t;

// Encodes the packets of |layout|. |ownership_address| is an eight-byte aligned
// device word that starts at zero and is writable by every queue recording the
// program. Cold: allocates once and enters no driver.
iree_status_t iree_hal_amd_gpu_pm4_capture_program_create(
    const amdf_gpu_profiling_api_t* api,
    const amdf_gpu_counter_layout_t* layout, uint64_t ownership_address,
    iree_allocator_t host_allocator,
    iree_hal_amd_gpu_pm4_capture_program_t** out_program);

void iree_hal_amd_gpu_pm4_capture_program_free(
    iree_hal_amd_gpu_pm4_capture_program_t* program);

// Returns the words of both sequences around one measured dispatch. Zero for
// NULL, which measures nothing.
static inline uint32_t iree_hal_amd_gpu_pm4_sampling_word_count(
    const iree_hal_amd_gpu_pm4_capture_program_t* program) {
  return program ? program->begin.word_count + program->end.word_count : 0;
}

// Writes |sequence| for the result at |result_address| and returns the end of
// the written words.
uint32_t* iree_hal_amd_gpu_pm4_capture_sequence_emit(
    const iree_hal_amd_gpu_pm4_capture_sequence_t* sequence,
    uint64_t result_address, uint32_t* words);

// Forgets the record previously written to |result|. Call it before |result| is
// reused so that a missing write is not decoded as the earlier one.
void iree_hal_amd_gpu_pm4_capture_result_reset(void* result);

// Decodes a retired result record of |result_length| bytes at eight-byte
// alignment. |out_values| holds the layout's value_count entries. Returns
// IREE_STATUS_DATA_LOSS for a record that no equal selection completed.
// |out_contended| reports an overlapping interval or a foreign collector.
iree_status_t iree_hal_amd_gpu_pm4_capture_program_decode(
    const iree_hal_amd_gpu_pm4_capture_program_t* program, const void* result,
    uint64_t* out_values, bool* out_contended);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_AMD_GPU_QUEUE_PM4_CAPTURE_H_
