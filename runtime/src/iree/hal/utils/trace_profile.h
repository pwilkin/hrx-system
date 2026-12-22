// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_UTILS_TRACE_PROFILE_H_
#define IREE_HAL_UTILS_TRACE_PROFILE_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

//===----------------------------------------------------------------------===//
// iree_hal_trace_profile_t
//===----------------------------------------------------------------------===//

// Collects execution traces for one profiling session through a capture set.
//
// A driver that implements iree_hal_capture_set_t creates one of these when a
// session requests IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_TRACES. The driver
// places the capture interval around whole operations and owns one result range
// for the session; this object owns everything that does not depend on the
// hardware:
//
//   * creating the capture set from the session's options,
//   * the session's trace limit and the use of the one result range,
//   * the trace and collection records.
//
// The result range passes through these steps:
//
//   claim -> deliver -> flush -> recycle
//
// Between claim and deliver it belongs to the claiming operation, afterwards to
// the flush. An operation that claimed it ends with exactly one successful
// deliver, lose or cancel. A selected operation that could not claim it runs
// untraced and has already been accounted.
//
// Thread-safe unless noted.
typedef struct iree_hal_trace_profile_t iree_hal_trace_profile_t;

// Creation parameters. Storage is borrowed for the call.
typedef struct iree_hal_trace_profile_params_t {
  // Session options supplying the trace selection and limit.
  const iree_hal_device_profiling_options_t* options;
  // Family whose queues trace. The device must outlive the object.
  const iree_hal_queue_family_t* queue_family;
  // Session-local physical device ordinal written to every record.
  uint32_t physical_device_ordinal;
  // Which work can appear in a trace.
  iree_hal_profile_collection_attribution_t attribution;
  // Whether the implementation reports CONTENDED when another user of the
  // tracing hardware overlaps an interval.
  bool detects_contention;
} iree_hal_trace_profile_params_t;

// Creates the capture set and allocates all host storage except the result.
//
// Calls no sink, so a rejected request leaves no trace in the profile. Holds
// the device's stable clocks until the object is freed when they are available.
// Without them traces are still collected and the collection record says so.
//
// Returns the status of iree_hal_capture_set_create for a request the device
// cannot serve, and IREE_STATUS_UNIMPLEMENTED for a trace format that profiles
// cannot name.
iree_status_t iree_hal_trace_profile_create(
    const iree_hal_trace_profile_params_t* params,
    iree_allocator_t host_allocator, iree_hal_trace_profile_t** out_profile);

// Releases the set and its clocks. No operation may hold a claim. A delivered
// trace that was not flushed is dropped.
void iree_hal_trace_profile_free(iree_hal_trace_profile_t* profile);

// Returns the set to place around operations. Borrowed from |profile|. Its info
// gives the length and alignment of the result range.
iree_hal_capture_set_t* iree_hal_trace_profile_capture_set(
    const iree_hal_trace_profile_t* profile);

// Tries to take the result range for one selected operation. On failure the
// operation is accounted as skipped, because the session has reached its limit
// or the range still holds another trace.
bool iree_hal_trace_profile_claim(iree_hal_trace_profile_t* profile);

// Gives an unused claim back for an operation that will never run. The
// operation is not accounted and does not count against the limit.
void iree_hal_trace_profile_cancel(iree_hal_trace_profile_t* profile);

// Accounts the claiming operation as retired, with its trace in |result|.
// Returns false if the result is incomplete; the operation then still holds the
// claim and ends with lose.
//
// |trace| supplies the attribution fields and flags; the trace identity, format
// and physical device are filled in. |result| is borrowed and stays unchanged
// until iree_hal_trace_profile_recycle. Reads no trace bytes and calls no sink.
bool iree_hal_trace_profile_deliver(
    iree_hal_trace_profile_t* profile,
    const iree_hal_profile_executable_trace_record_t* trace,
    iree_const_byte_span_t result);

// Accounts the claiming operation as retired with its trace discarded, and
// frees the result range.
void iree_hal_trace_profile_lose(iree_hal_trace_profile_t* profile,
                                 iree_hal_profile_collection_reasons_t reasons);

// Accounts a selected operation that ran untraced without asking for the range.
void iree_hal_trace_profile_skip(iree_hal_trace_profile_t* profile,
                                 iree_hal_profile_collection_reasons_t reasons);

// Returns true while a delivered trace waits for flush and recycle.
//
// A trace refers to executables and dispatch events the driver writes itself.
// Ask first, write those, then flush with the answer.
bool iree_hal_trace_profile_is_ready(iree_hal_trace_profile_t* profile);

// Writes the delivered trace if |ready|, one chunk for each partition, and the
// current collection record.
//
// |metadata| supplies the session identity and stream name of each chunk. After
// a failed write the next call continues with the same partition. Externally
// synchronized with other calls to flush and recycle; may overlap everything
// else.
iree_status_t iree_hal_trace_profile_flush(
    iree_hal_trace_profile_t* profile, iree_hal_profile_sink_t* sink,
    const iree_hal_profile_chunk_metadata_t* metadata, bool ready);

// Frees the result range for another claim after a successful flush.
// Synchronized like flush.
void iree_hal_trace_profile_recycle(iree_hal_trace_profile_t* profile);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_UTILS_TRACE_PROFILE_H_
