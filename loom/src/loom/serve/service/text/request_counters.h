// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_REQUEST_COUNTERS_H_
#define LOOM_SERVE_SERVICE_TEXT_REQUEST_COUNTERS_H_

#include "loom/runtime/command/counter_capture.h"
#include "loom/serve/service/text/model.h"
#include "loom/serve/service/text/response.h"

#ifdef __cplusplus
extern "C" {
#endif

// Phase and counters named by a request.
typedef struct loom_serve_text_counter_selection_t {
  // Counted phase: prefill when true, otherwise decode.
  bool prefill;
  // Number of entries in |names|.
  iree_host_size_t name_count;
  // Counter or common metric names borrowed from the parsed text.
  iree_string_view_t names[LOOM_COUNTER_CAPTURE_MAX_COUNTERS];
} loom_serve_text_counter_selection_t;

// Parses `PHASE=NAME[,NAME...]`, where PHASE is `prefill` or `decode`.
iree_status_t loom_serve_text_counter_selection_parse(
    iree_string_view_t text,
    loom_serve_text_counter_selection_t* out_selection);

// Counters around every stage submission of one phase of one request.
//
// The serialized model owner calls every function. Stages are recorded again
// with a capture interval the first time the phase submits them; the ordinary
// recordings and other requests' epochs are unaffected. A missing count never
// fails the request: the report says what is missing. An error that the driver
// returns while it reads results fails the submission like any device error.
typedef struct loom_serve_text_request_counters_t
    loom_serve_text_request_counters_t;

// Prepares the counters on the model's dispatch queue. Fails when the device
// lacks one or cannot count them together, before any request work starts. The
// device keeps what the counters require of it, such as fixed clocks, until
// finish_phase or free. The model outlives the result.
iree_status_t loom_serve_text_request_counters_allocate(
    loom_serve_text_model_t* model,
    const loom_serve_text_counter_selection_t* selection,
    iree_allocator_t host_allocator,
    loom_serve_text_request_counters_t** out_counters);

// Releases the counters. Accepted queue work retains its own resources. NULL is
// accepted.
void loom_serve_text_request_counters_free(
    loom_serve_text_request_counters_t* counters);

// Whether an epoch that advances the request in the given phase is counted.
bool loom_serve_text_request_counters_match(
    const loom_serve_text_request_counters_t* counters, bool prefill);

// Installs the counting recordings for the next model submission. No previous
// epoch of this request may be incomplete.
void loom_serve_text_request_counters_begin_submission(
    loom_serve_text_request_counters_t* counters);

// Restores the ordinary recordings after the submission returned.
void loom_serve_text_request_counters_end_submission(
    loom_serve_text_request_counters_t* counters);

// Notes that the queue accepted a submission with |epoch_count| device epochs
// of the phase. Exactly one of the next two functions follows once it
// completed, or none if the epochs did not run.
void loom_serve_text_request_counters_issue_epochs(
    loom_serve_text_request_counters_t* counters, iree_host_size_t epoch_count);

// Adds the issued epochs and the results of their submission. |shared| tells
// that it also advanced other requests and |mixed_phases| that it also advanced
// this request's other phase.
void loom_serve_text_request_counters_complete_epochs(
    loom_serve_text_request_counters_t* counters, bool shared,
    bool mixed_phases);

// Adds the issued epochs without results: their submission also advanced this
// request's other phase if |mixed_phases|, or else another request's counters
// occupied it.
void loom_serve_text_request_counters_skip_epochs(
    loom_serve_text_request_counters_t* counters, bool mixed_phases);

// Releases the device resources once the phase is over. The report remains.
void loom_serve_text_request_counters_finish_phase(
    loom_serve_text_request_counters_t* counters);

// Borrows the accumulated report, or NULL for NULL |counters|.
const loom_serve_text_hardware_counters_t*
loom_serve_text_request_counters_report(
    const loom_serve_text_request_counters_t* counters);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_REQUEST_COUNTERS_H_
