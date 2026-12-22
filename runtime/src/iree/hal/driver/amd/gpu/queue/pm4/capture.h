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

// Bytes at the start of the ownership allocation of one device. Counters and
// traces use separate hardware, so each kind has its own word in its own cache
// line, and an interval of one kind does not contend with the other kind.
#define IREE_HAL_AMD_GPU_PM4_CAPTURE_OWNERSHIP_LENGTH 128

// Indivisible packets that open or close one capture interval.
//
// The words are encoded against result address zero. A user replaces each DWORD
// named by |fixups| as amdf_gpu_trace_relocation_t describes, with the result's
// address; an address in memory takes two entries. Replacing the first DWORD of
// the sequence with |skip_header| turns all of it into one NOP; |words[0]|
// restores it.
typedef struct iree_hal_amd_gpu_pm4_capture_sequence_t {
  // Packet words, owned by the program.
  const uint32_t* words;
  // Address-dependent DWORDs in ascending order.
  const amdf_gpu_trace_relocation_t* fixups;
  // Number of packet words.
  uint32_t word_count;
  // Number of address-dependent DWORDs.
  uint32_t fixup_count;
  // NOP header covering all of |words|.
  uint32_t skip_header;
} iree_hal_amd_gpu_pm4_capture_sequence_t;

// Immutable packets and result layout of one counter selection or one trace.
//
// libamdf supplies the native packets. This program adds what a HAL result
// needs around them: a completion signature, and an ownership word shared by
// all intervals of one kind on a device. An interval stores its result address
// in that word while it runs. It records the word before taking it and before
// giving it up, so decoding can report another interval that ran at the same
// time. Overlap is reported and not prevented. Counter packets never wait for
// a register, so an overlap only costs their values. The end of a trace waits
// for the trace hardware, so callers must keep traces of two queues apart.
//
// Counter intervals that follow each other on one queue can form a series. They
// share one claim of the hardware and one record head, and each adds a sample.
// A head followed by one sample is the result of a single interval.
typedef struct iree_hal_amd_gpu_pm4_capture_program_t {
  // Allocator owning this object and its trailing arrays.
  iree_allocator_t host_allocator;
  // Borrowed table, valid while the provider is loaded.
  const amdf_gpu_profiling_api_t* api;
  // Whether |trace| is the native plan instead of |counters|.
  bool is_trace;
  // Native plan the packets and results follow.
  union {
    amdf_gpu_counter_layout_t counters;
    amdf_gpu_trace_layout_t trace;
  };
  // Waits for earlier compute work and starts the capture.
  iree_hal_amd_gpu_pm4_capture_sequence_t begin;
  // Waits for the measured compute work and stops the capture.
  iree_hal_amd_gpu_pm4_capture_sequence_t end;
  // Nonzero value identifying a complete result of an equal selection.
  uint32_t signature;
  // Bytes of one result record.
  uint32_t result_length;
  // Power-of-two alignment of a result record's address.
  uint32_t result_alignment;
  // Offset of this program's own header in the result record. Counters follow
  // it; a trace precedes it, because trace storage needs page alignment.
  uint32_t header_offset;
  // Bytes of a counter record in front of its sample. The sample covers the
  // rest of |result_length|.
  uint32_t head_length;
  // Parts of |begin| and |end| that a series of counter intervals repeats or
  // shares. Empty for a trace.
  struct {
    // Waits for earlier compute work, claims the hardware and programs it.
    // Takes the address of the head.
    iree_hal_amd_gpu_pm4_capture_sequence_t open;
    // Starts one interval at zero. The queue must not run compute work.
    iree_hal_amd_gpu_pm4_capture_sequence_t start;
    // Ends one interval under the same condition. Takes the address of the
    // sample, which is posted until |close| completes.
    iree_hal_amd_gpu_pm4_capture_sequence_t sample;
    // Gives up the hardware and completes the record. Takes the address of the
    // head.
    iree_hal_amd_gpu_pm4_capture_sequence_t close;
  } series;
} iree_hal_amd_gpu_pm4_capture_program_t;

// Encodes the packets of a counter |layout|. |ownership_address| is an
// eight-byte aligned device range of
// IREE_HAL_AMD_GPU_PM4_CAPTURE_OWNERSHIP_LENGTH bytes that starts at zero and
// is writable by every queue recording the program. Cold: allocates once and
// enters no driver.
iree_status_t iree_hal_amd_gpu_pm4_capture_program_create(
    const amdf_gpu_profiling_api_t* api,
    const amdf_gpu_counter_layout_t* layout, uint64_t ownership_address,
    iree_allocator_t host_allocator,
    iree_hal_amd_gpu_pm4_capture_program_t** out_program);

// Encodes the packets of a trace |layout| under the same rules. Returns
// IREE_STATUS_OUT_OF_RANGE when one result would not fit 32-bit offsets.
iree_status_t iree_hal_amd_gpu_pm4_capture_program_create_trace(
    const amdf_gpu_profiling_api_t* api, const amdf_gpu_trace_layout_t* layout,
    uint64_t ownership_address, iree_allocator_t host_allocator,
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
void iree_hal_amd_gpu_pm4_capture_result_reset(
    const iree_hal_amd_gpu_pm4_capture_program_t* program, void* result);

// Decodes a retired counter record of |result_length| bytes at eight-byte
// alignment. |out_values| holds the layout's value_count entries. Returns
// IREE_STATUS_DATA_LOSS for a record that no equal selection completed.
// |out_contended| reports an overlapping interval or a foreign collector.
iree_status_t iree_hal_amd_gpu_pm4_capture_program_decode(
    const iree_hal_amd_gpu_pm4_capture_program_t* program, const void* result,
    uint64_t* out_values, bool* out_contended);

// Decodes a retired trace record under the same rules. |out_results| holds one
// entry for each engine of the layout. Reads no trace bytes.
iree_status_t iree_hal_amd_gpu_pm4_capture_program_decode_trace(
    const iree_hal_amd_gpu_pm4_capture_program_t* program, const void* result,
    amdf_gpu_trace_result_t* out_results, bool* out_contended);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_AMD_GPU_QUEUE_PM4_CAPTURE_H_
