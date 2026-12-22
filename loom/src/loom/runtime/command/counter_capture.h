// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Named hardware counters around recorded commands, with results reduced to one
// total per counter. HAL captures supply the counters and define their meaning.

#ifndef LOOM_RUNTIME_COMMAND_COUNTER_CAPTURE_H_
#define LOOM_RUNTIME_COMMAND_COUNTER_CAPTURE_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "loom/util/json.h"
#include "loom/util/stream.h"

#ifdef __cplusplus
extern "C" {
#endif

// Most counters one capture can request.
#define LOOM_COUNTER_CAPTURE_MAX_COUNTERS 16
// Bytes available for a counter name in a result.
#define LOOM_COUNTER_CAPTURE_NAME_CAPACITY 64

// Counters one queue family captures together and storage for their results.
typedef struct loom_counter_capture_t {
  // Selection that command buffers record around the measured commands.
  iree_hal_capture_set_t* set;
  // Host-visible storage of |slot_count| results.
  iree_hal_buffer_t* buffer;
  // Number of intervals whose results the buffer can hold at once.
  iree_host_size_t slot_count;
  // Byte distance between the results of consecutive slots.
  iree_device_size_t slot_stride;
  // Number of entries in |counters|.
  iree_host_size_t counter_count;
  // Definitions in requested order. Strings are borrowed from the device.
  iree_hal_capture_counter_info_t counters[LOOM_COUNTER_CAPTURE_MAX_COUNTERS];
} loom_counter_capture_t;

// One counter's result, reduced over intervals and hardware instances.
typedef struct loom_captured_counter_t {
  // Length of |name|.
  iree_host_size_t name_length;
  // Name used by the implementation, truncated when necessary.
  char name[LOOM_COUNTER_CAPTURE_NAME_CAPACITY];
  // Portable meaning, or NATIVE.
  iree_hal_capture_metric_t metric;
  // Unit of every value.
  iree_hal_capture_unit_t unit;
  // Member of iree_hal_capture_value_t that holds every value.
  iree_hal_capture_value_type_t value_type;
  // What each instance is.
  iree_hal_capture_instance_t instance;
  // Work that can contribute to the values.
  iree_hal_capture_attribution_t attribution;
  // Definition and check status reported by the implementation.
  iree_hal_capture_counter_flags_t flags;
  // Number of instances.
  uint32_t instance_count;
  // Sum over all instances and intervals. Not meaningful for percentages and
  // rates.
  iree_hal_capture_value_t total;
  // Smallest value of any instance in any interval.
  iree_hal_capture_value_t minimum;
  // Largest value of any instance in any interval.
  iree_hal_capture_value_t maximum;
} loom_captured_counter_t;

// Zero-initialized accumulation of captured intervals.
typedef struct loom_counter_capture_result_t {
  // Number of intervals collected; zero when nothing was measured.
  iree_host_size_t interval_count;
  // True when other profiling used the counters around the same time. The
  // values may include its work.
  bool contended;
  // Number of entries in |counters|.
  iree_host_size_t counter_count;
  // Results in requested order.
  loom_captured_counter_t counters[LOOM_COUNTER_CAPTURE_MAX_COUNTERS];
} loom_counter_capture_result_t;

// Prepares to capture the named counters on |queue_family|.
//
// A name is one of the implementation's own counter names or a common metric
// name such as "subgroups". Fails if the family does not support captures,
// lacks a counter or cannot count the selection at once. |pool| supplies
// host-mappable storage for |slot_count| results that the family can write. The
// device keeps whatever the counters require of it, such as fixed clocks, until
// deinitialization. |out_capture| is untouched on failure.
iree_status_t loom_counter_capture_initialize(
    const iree_hal_queue_family_t* queue_family, iree_hal_pool_t* pool,
    iree_host_size_t slot_count, iree_string_view_list_t names,
    iree_allocator_t host_allocator, loom_counter_capture_t* out_capture);

// Releases the selection and its storage. Accepted queue work retains both.
void loom_counter_capture_deinitialize(loom_counter_capture_t* capture);

// Returns the range that receives one interval's result.
iree_hal_buffer_ref_t loom_counter_capture_slot(
    const loom_counter_capture_t* capture, iree_host_size_t slot);

// Clears the first |slot_count| results so that collecting one fails if no
// execution wrote it. No queue work may be using them.
iree_status_t loom_counter_capture_reset(loom_counter_capture_t* capture,
                                         iree_host_size_t slot_count);

// Adds the result in |slot| to |result| after its execution completed.
// |host_allocator| supplies storage for the duration of the call.
iree_status_t loom_counter_capture_collect(
    const loom_counter_capture_t* capture, iree_host_size_t slot,
    iree_allocator_t host_allocator, loom_counter_capture_result_t* result);

// Writes an array with the name, definition and values of each counter.
iree_status_t loom_counter_capture_write_counters_json(
    const loom_counter_capture_result_t* result, loom_output_stream_t* stream);

// Appends what limits the meaning of the values as array elements:
//   contended            another profiler used the counters
//   device_wide_counter  work of other queues and processes is counted too
//   unverified_counter   a definition was not checked on this exact hardware
iree_status_t loom_counter_capture_write_warnings_json(
    const loom_counter_capture_result_t* result,
    loom_json_array_writer_t* warnings);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_COMMAND_COUNTER_CAPTURE_H_
