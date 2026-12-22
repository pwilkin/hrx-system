// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_AMD_GPU_PROFILE_H_
#define IREE_HAL_DRIVER_AMD_GPU_PROFILE_H_

#include "iree/hal/api.h"
#include "iree/hal/driver/amd/gpu/image/image.h"
#include "iree/hal/utils/counter_profile.h"
#include "iree/hal/utils/trace_profile.h"

#ifdef __cplusplus
extern "C" {
#endif

// Device-owned session with bounded, independently synchronized queue streams.
// Begin/end require idle queues and external serialization with submission.
// Appending never allocates or calls a sink. Begin, flush, end, and cold queue
// registration own sink calls; new queues emit metadata before accepting work.
typedef struct iree_hal_amd_gpu_profile_t iree_hal_amd_gpu_profile_t;

// Host-only reflection and original artifact bytes, independent of native
// executable allocations.
// Captured events may retain this resource until a later explicit flush without
// retaining the executable or any of its device memory.
typedef struct iree_hal_amd_gpu_profile_executable_t
    iree_hal_amd_gpu_profile_executable_t;

// Captures the admitted image and its native placements without retaining the
// executable. The native executable loader supplies a contiguous image source;
// metadata shares that host storage and copies the load addresses. All
// addresses refer to normalized image offset zero on this device.
iree_status_t iree_hal_amd_gpu_profile_executable_create(
    iree_hal_executable_t* executable, const iree_hal_amd_gpu_image_t* image,
    uint32_t load_count, const uint64_t* load_addresses,
    iree_allocator_t host_allocator,
    iree_hal_amd_gpu_profile_executable_t** out_metadata);

// Appends a newly placed queue variant to the retained host history. Flush
// serializes the resulting load records independently of native image lifetime.
// The executable serializes additions; flush may run concurrently with them.
// NULL metadata requires no work; failure leaves the prior history unchanged.
iree_status_t iree_hal_amd_gpu_profile_executable_add_load(
    iree_hal_amd_gpu_profile_executable_t* metadata, uint64_t virtual_base,
    uint64_t byte_length, uint64_t address);

void iree_hal_amd_gpu_profile_executable_retain(
    iree_hal_amd_gpu_profile_executable_t* metadata);
void iree_hal_amd_gpu_profile_executable_release(
    iree_hal_amd_gpu_profile_executable_t* metadata);
uint64_t iree_hal_amd_gpu_profile_executable_id(
    const iree_hal_amd_gpu_profile_executable_t* metadata);

// Recording-time attribution. The executable metadata is borrowed from the
// recording owner or direct capture. Completed profile records retain it.
typedef struct iree_hal_amd_gpu_profile_dispatch_t {
  // Host-only executable identity and function reflection.
  iree_hal_amd_gpu_profile_executable_t* executable;
  // Static attribution; invocation identity and timestamps are filled later.
  iree_hal_profile_dispatch_event_t event;
} iree_hal_amd_gpu_profile_dispatch_t;

// Counter interval around one dispatch.
typedef struct iree_hal_amd_gpu_profile_interval_t {
  // Position of the interval's sample among those of one execution.
  uint32_t index;
  // Zero, or why the dispatch has no interval.
  iree_hal_profile_collection_reasons_t omission;
  // Offset of the record head the interval shares with others of its series,
  // from the execution's first result.
  uint64_t head_offset;
  // Offset of the interval's own sample from the same place.
  uint64_t sample_offset;
} iree_hal_amd_gpu_profile_interval_t;

// Native dispatch interval owned through host retirement. PM4 samples bracket
// dispatch issue and completion joins; AQL samples are written by firmware in
// native completion signals. Raw ticks use the queue's declared frequency
// without an inferred host epoch and do not describe wave occupancy.
typedef struct iree_hal_amd_gpu_profile_sample_t {
  // Native dispatch-start clock tick.
  uint64_t begin;
  // Native dispatch-end clock tick.
  uint64_t end;
} iree_hal_amd_gpu_profile_sample_t;

// An independently retiring dispatch range. Its native owner keeps samples
// alive until completion copies them into the bounded host stream. Chunked
// publication stores this view in each retirement record, not the shared
// invocation: later publication can overlap earlier retirement.
typedef struct iree_hal_amd_gpu_profile_completion_t {
  // First timestamp pair, or NULL for metadata-only capture.
  const iree_hal_amd_gpu_profile_sample_t* samples;
  // Byte distance between timestamp pairs; zero for metadata-only capture.
  uint32_t sample_stride;
  // First dispatch in the immutable command metadata, or zero for direct work.
  uint32_t first;
  // Completed dispatches in this range, including metadata-only dispatches.
  uint32_t count;
  // Native sample-storage prefix returned after host collection; zero when
  // this range has no timestamp storage.
  uint64_t samples_end;
} iree_hal_amd_gpu_profile_completion_t;

// Host-only command metadata retained independently of resident IB storage.
typedef struct iree_hal_amd_gpu_profile_commands_t
    iree_hal_amd_gpu_profile_commands_t;
iree_status_t iree_hal_amd_gpu_profile_commands_create(
    const iree_hal_profile_command_buffer_record_t* record,
    iree_allocator_t host_allocator,
    iree_hal_amd_gpu_profile_commands_t** out_commands);
void iree_hal_amd_gpu_profile_commands_retain(
    iree_hal_amd_gpu_profile_commands_t* commands);
void iree_hal_amd_gpu_profile_commands_release(
    iree_hal_amd_gpu_profile_commands_t* commands);
// Appends while recording and retains dispatch.executable. Intervals are
// numbered in recording order. After sealing, all consumers only read the
// array; no invocation revisits native command bytes.
iree_status_t iree_hal_amd_gpu_profile_commands_append(
    iree_hal_amd_gpu_profile_commands_t* commands,
    iree_hal_amd_gpu_profile_dispatch_t dispatch,
    iree_hal_amd_gpu_profile_interval_t interval);
uint32_t iree_hal_amd_gpu_profile_commands_count(
    const iree_hal_amd_gpu_profile_commands_t* commands);

// Reserves results of one execution while recording. Counter intervals of one
// series share a head of |length| bytes, which is the same for every series.
// |length| keeps the alignment of the storage.
iree_status_t iree_hal_amd_gpu_profile_commands_reserve_head(
    iree_hal_amd_gpu_profile_commands_t* commands, uint32_t length,
    uint64_t* out_offset);

// Reserves the sample of one interval under the same rules.
uint64_t iree_hal_amd_gpu_profile_commands_reserve_sample(
    iree_hal_amd_gpu_profile_commands_t* commands, uint32_t length);

// Optional inline capture metadata, present only during a profiling session.
// The operation's publication owner alone updates this record. A native
// operation may publish several chunks but contributes one public queue event.
typedef struct iree_hal_amd_gpu_profile_operation_t {
  // Public identity and admission facts, copied to the stream at readiness.
  iree_hal_profile_queue_event_t event;
  // Borrowed host metadata for recorded dispatches, or NULL for direct work.
  iree_hal_amd_gpu_profile_commands_t* commands;
  // Direct dispatch attribution; executable metadata is borrowed by capture.
  iree_hal_amd_gpu_profile_dispatch_t dispatch;
  // Whole-operation completion facts. Chunked execution derives independent
  // subranges and sample views in each native retirement record.
  iree_hal_amd_gpu_profile_completion_t completion;
  // Leading counter samples covered by the session's sample limit. Zero if the
  // queue runs the operation without measuring it. All results of the operation
  // follow its timestamp pairs in the same sample storage.
  uint32_t sampled_count;
  // iree_hal_profile_collection_reasons_t of an operation that is not measured.
  uint16_t capture_omission;
  // The stream has received this operation, including a possible ring drop.
  bool recorded;
  // The operation holds the claim on the session's trace. Its queue brackets
  // the whole operation with the trace packets.
  bool traced;
} iree_hal_amd_gpu_profile_operation_t;

// Alignment of an operation's sample storage and of its first counter result.
#define IREE_HAL_AMD_GPU_PROFILE_STORAGE_ALIGNMENT 16

// Returns how many counter samples |operation| writes, including those beyond
// the session's sample limit.
uint32_t iree_hal_amd_gpu_profile_capture_count(
    const iree_hal_amd_gpu_profile_operation_t* operation);

// Returns the offsets of the record heads that |operation| writes when it is
// measured, from its first counter result.
const uint64_t* iree_hal_amd_gpu_profile_operation_heads(
    const iree_hal_amd_gpu_profile_operation_t* operation, uint32_t* out_count);

// Returns the offset of the first counter result in |operation|'s storage.
static inline uint64_t iree_hal_amd_gpu_profile_captures_offset(
    const iree_hal_amd_gpu_profile_operation_t* operation) {
  return iree_align_uint64((uint64_t)operation->completion.count *
                               operation->completion.sample_stride,
                           IREE_HAL_AMD_GPU_PROFILE_STORAGE_ALIGNMENT);
}

// Returns the sample storage |operation| needs: its timestamp pairs followed by
// its counter results. A direct dispatch has one of |result_length| bytes. Zero
// if it records neither.
uint64_t iree_hal_amd_gpu_profile_storage_length(
    const iree_hal_amd_gpu_profile_operation_t* operation,
    uint32_t result_length);

// Execution traces of one session. All storage outlives the session.
typedef struct iree_hal_amd_gpu_profile_traces_t {
  // Capture set, limit and records, or NULL when the session has no traces.
  iree_hal_trace_profile_t* profile;
  // GPU address of the result range.
  uint64_t address;
  // Host view of the result range.
  iree_byte_span_t result;
} iree_hal_amd_gpu_profile_traces_t;

// Begins the requested capture and emits device/queue metadata. Unsupported
// families fail before starting a sink session. An empty request returns NULL.
// The filter pattern is copied and the sink remains retained until end.
// |counters| is retained and required exactly when counter samples are
// requested; its stable clocks are given back at end. |traces| is copied and
// required exactly when executable traces are requested.
iree_status_t iree_hal_amd_gpu_profile_begin(
    const iree_hal_device_profiling_options_t* options,
    iree_hal_profile_session_id_t session_id, uint32_t queue_count,
    uint64_t timestamp_frequency_hz, iree_hal_counter_profile_t* counters,
    const iree_hal_amd_gpu_profile_traces_t* traces,
    iree_allocator_t host_allocator, iree_hal_amd_gpu_profile_t** out_profile);

// Prepares one device-assigned coordinate before the queue accepts work.
// Existing streams and their completed records remain stable through queue
// replacement. The caller serializes registration per coordinate; registration
// may overlap flush and other producers. Metadata is emitted by explicit flush
// before any events from the new stream. No sink callback runs during
// registration. NULL is a no-op; failure leaves the coordinate unregistered.
iree_status_t iree_hal_amd_gpu_profile_register_queue(
    iree_hal_amd_gpu_profile_t* profile, uint32_t queue_ordinal);

// These session queries consume immutable captured options and do no work.
bool iree_hal_amd_gpu_profile_captures_dispatches(
    const iree_hal_amd_gpu_profile_t* profile);
bool iree_hal_amd_gpu_profile_timestamps_dispatches(
    const iree_hal_amd_gpu_profile_t* profile);

// Returns the session's counter sampling, or NULL without any. Borrowed from
// |profile|, which may be NULL.
iree_hal_counter_profile_t* iree_hal_amd_gpu_profile_counters(
    const iree_hal_amd_gpu_profile_t* profile);

// Returns the session's execution traces, or NULL without any. Borrowed from
// |profile|, which may be NULL.
const iree_hal_amd_gpu_profile_traces_t* iree_hal_amd_gpu_profile_traces(
    const iree_hal_amd_gpu_profile_t* profile);

// Asks for the session's trace on behalf of an accepted |operation| whose
// completion facts are set. |conflict| is zero or why the queue cannot trace
// it. Sets |operation|->traced and returns true if the operation got the claim.
// Otherwise it runs untraced and has been accounted if the filter selects it.
//
// A recording is selected when at least one of its dispatches is. Visits every
// recorded dispatch if the filter has a command or function predicate.
bool iree_hal_amd_gpu_profile_claim_trace(
    iree_hal_amd_gpu_profile_t* profile,
    iree_hal_profile_collection_reasons_t conflict,
    iree_hal_amd_gpu_profile_operation_t* operation);

// Gives back what |operation| claimed when its queue did not accept it. NULL is
// a no-op. An accepted operation that fails before publication gives it back
// when it is recorded as not ready.
void iree_hal_amd_gpu_profile_operation_cancel(
    iree_hal_amd_gpu_profile_t* profile,
    iree_hal_amd_gpu_profile_operation_t* operation);

// Selects an entire recording using predicates known without visiting its
// commands. Individual command/function predicates are evaluated at retirement
// using retained metadata; the native sample layout stays unchanged. False
// suppresses capture and its metadata requirement for the whole invocation.
bool iree_hal_amd_gpu_profile_captures_commands(
    const iree_hal_amd_gpu_profile_t* profile, uint32_t queue_ordinal,
    uint64_t command_buffer_id);

// Selects dispatch artifacts using all active predicates. Direct calls use
// command_buffer_id=0 and cannot match a command-index predicate. Names are
// borrowed for this call; no allocation or executable lookup is performed.
bool iree_hal_amd_gpu_profile_captures_dispatch(
    const iree_hal_amd_gpu_profile_t* profile, uint32_t queue_ordinal,
    uint64_t command_buffer_id, uint32_t command_index,
    iree_string_view_t function_name);

// Called before returning native sample-storage credit or captured resource
// references. Copies completed samples and immutable attribution to bounded
// host rings, retaining only host metadata. No sink/native call or allocation.
void iree_hal_amd_gpu_profile_operation_complete(
    iree_hal_amd_gpu_profile_t* profile,
    const iree_hal_amd_gpu_profile_operation_t* operation,
    const iree_hal_amd_gpu_profile_completion_t* completion);

// Writes stable stream snapshots outside their mutexes. Failed writes retain
// the snapshot for retry. The caller serializes flush/end with each other.
iree_status_t iree_hal_amd_gpu_profile_flush(
    iree_hal_amd_gpu_profile_t* profile);

// Flushes, ends, and frees the session even when sink callbacks fail.
iree_status_t iree_hal_amd_gpu_profile_end(iree_hal_amd_gpu_profile_t* profile);

// Initializes identity at acceptance. The caller fills type-specific fields
// before transferring the capture to its execution owner.
void iree_hal_amd_gpu_profile_operation_initialize(
    iree_hal_amd_gpu_profile_t* profile, uint32_t queue_ordinal,
    iree_hal_profile_queue_event_type_t type, iree_host_size_t wait_count,
    iree_host_size_t signal_count, iree_host_size_t operation_count,
    iree_hal_amd_gpu_profile_operation_t* operation);

// Records actual software deferral before first native publication/readiness.
static inline void iree_hal_amd_gpu_profile_operation_defer(
    iree_hal_amd_gpu_profile_operation_t* operation) {
  if (operation && !operation->recorded) {
    operation->event.flags |=
        IREE_HAL_PROFILE_QUEUE_EVENT_FLAG_SOFTWARE_DEFERRED;
    operation->event.dependency_strategy =
        IREE_HAL_PROFILE_QUEUE_DEPENDENCY_STRATEGY_SOFTWARE_DEFER;
  }
}

// Publishes an operation once. Readiness is host-observable admission to the
// executor, not GPU execution time. Failed admission uses ready=false. Native
// wait packets are counted independently of a prior host deferral.
void iree_hal_amd_gpu_profile_operation_record(
    iree_hal_amd_gpu_profile_t* profile,
    iree_hal_amd_gpu_profile_operation_t* operation, bool ready,
    uint32_t native_wait_count);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_HAL_DRIVER_AMD_GPU_PROFILE_H_
