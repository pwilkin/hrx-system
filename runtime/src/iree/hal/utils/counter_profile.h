// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_UTILS_COUNTER_PROFILE_H_
#define IREE_HAL_UTILS_COUNTER_PROFILE_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

//===----------------------------------------------------------------------===//
// iree_hal_counter_profile_t
//===----------------------------------------------------------------------===//

// Collects counter samples for one profiling session through capture sets.
//
// A driver that implements iree_hal_capture_set_t creates one of these when a
// session requests IREE_HAL_DEVICE_PROFILING_DATA_COUNTER_SAMPLES. The driver
// places capture intervals around the selected dispatches and owns their result
// storage; this object owns everything that does not depend on the hardware:
//
//   * resolving counter names and the default selection to a capture set,
//   * the session's sample limit,
//   * bounded storage for decoded samples,
//   * the counter set, counter, sample and collection records.
//
// For every dispatch that matched the request and retired, the driver calls
// exactly one of deliver, skip or lose. The collection record then accounts for
// all of them.
//
// Recordings retain the object while they are recorded, which can outlive the
// session. Thread-safe unless noted.
typedef struct iree_hal_counter_profile_t iree_hal_counter_profile_t;

// Creation parameters. Storage is borrowed for the call.
typedef struct iree_hal_counter_profile_params_t {
  // Session options supplying the counter selection, the capture filter and the
  // sample limit.
  const iree_hal_device_profiling_options_t* options;
  // Family whose command buffers and queues capture. The device must outlive
  // the object.
  const iree_hal_queue_family_t* queue_family;
  // Session-local physical device ordinal written to every record.
  uint32_t physical_device_ordinal;
  // Whether the implementation reports CONTENDED when another user of the
  // counters overlaps an interval.
  bool detects_contention;
} iree_hal_counter_profile_params_t;

// Resolves the requested counters and allocates all sample storage.
//
// Calls no sink, so a rejected request leaves no trace in the profile. A name
// is either the implementation's name of a counter or the name of a common
// metric as returned by iree_hal_capture_metric_name. Without names the set
// holds one counter for each common metric the family has.
//
// Holds the device's stable clocks until iree_hal_counter_profile_end when they
// are available. Without them samples are still collected and the collection
// record says so.
//
// Returns IREE_STATUS_UNIMPLEMENTED if the family cannot capture or more than
// one counter set is requested, IREE_STATUS_UNAVAILABLE for an unknown name and
// IREE_STATUS_RESOURCE_EXHAUSTED when the hardware cannot count the named
// counters together.
iree_status_t iree_hal_counter_profile_create(
    const iree_hal_counter_profile_params_t* params,
    iree_allocator_t host_allocator, iree_hal_counter_profile_t** out_profile);

void iree_hal_counter_profile_retain(iree_hal_counter_profile_t* profile);
void iree_hal_counter_profile_release(iree_hal_counter_profile_t* profile);

// Returns the set to record. Borrowed from |profile|.
iree_hal_capture_set_t* iree_hal_counter_profile_capture_set(
    const iree_hal_counter_profile_t* profile);

// Returns the most samples the session keeps. A recording has no use for more
// intervals than that.
uint64_t iree_hal_counter_profile_limit(
    const iree_hal_counter_profile_t* profile);

// Returns true if some execution of a dispatch can match the capture filter.
//
// Evaluates everything known while recording. The queue is not known then, so a
// queue predicate has to be checked for each execution. Allocates nothing.
bool iree_hal_counter_profile_selects(const iree_hal_counter_profile_t* profile,
                                      uint64_t command_buffer_id,
                                      uint32_t command_index,
                                      iree_string_view_t function_name);

// Takes up to |count| samples from the session limit and returns how many were
// left. The driver measures nothing when none are left.
uint32_t iree_hal_counter_profile_reserve(iree_hal_counter_profile_t* profile,
                                          uint32_t count);

// Decodes a result and keeps it as the sample of one retired dispatch. |head|
// and |rest| are its two consecutive parts, so that intervals can share the
// first one. |rest| is empty when |head| holds the whole result.
//
// |sample| supplies the attribution fields and flags; identity, layout and the
// physical device are filled in. The dispatch counts as lost when the result is
// incomplete or the storage is full. Copies everything, allocates nothing and
// calls no sink.
void iree_hal_counter_profile_deliver(
    iree_hal_counter_profile_t* profile,
    const iree_hal_profile_counter_sample_record_t* sample,
    iree_const_byte_span_t head, iree_const_byte_span_t rest);

// Accounts |count| retired dispatches that ran without being measured.
void iree_hal_counter_profile_skip(
    iree_hal_counter_profile_t* profile,
    iree_hal_profile_collection_reasons_t reasons, uint64_t count);

// Accounts |count| retired dispatches whose measurement was discarded.
void iree_hal_counter_profile_lose(
    iree_hal_counter_profile_t* profile,
    iree_hal_profile_collection_reasons_t reasons, uint64_t count);

// Returns the position after the last kept sample.
//
// A sample refers to executables and dispatch events the driver writes itself.
// Read the position first, write those, then flush up to the position.
uint64_t iree_hal_counter_profile_position(iree_hal_counter_profile_t* profile);

// Writes the counter descriptions once, then the samples before |end_position|
// and the current collection record.
//
// |metadata| supplies the session identity and stream name of each chunk. A
// failed write keeps the samples for a retry. Externally synchronized with
// other calls to flush and end; may overlap everything else.
iree_status_t iree_hal_counter_profile_flush(
    iree_hal_counter_profile_t* profile, iree_hal_profile_sink_t* sink,
    const iree_hal_profile_chunk_metadata_t* metadata, uint64_t end_position);

// Gives the stable clocks back when the session ends. Recordings that still
// retain |profile| stay valid. Externally synchronized with flush.
void iree_hal_counter_profile_end(iree_hal_counter_profile_t* profile);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_UTILS_COUNTER_PROFILE_H_
