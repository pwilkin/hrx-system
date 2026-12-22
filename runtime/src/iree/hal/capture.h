// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_CAPTURE_H_
#define IREE_HAL_CAPTURE_H_

#include <stdbool.h>
#include <stdint.h>

#include "iree/base/api.h"
#include "iree/hal/queue.h"
#include "iree/hal/resource.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

typedef struct iree_hal_device_t iree_hal_device_t;

//===----------------------------------------------------------------------===//
// Capture counters
//===----------------------------------------------------------------------===//

// Identifies one counter of one queue family.
//
// Values are assigned by the implementation and are stable for one build of it
// on one device. Compare counters of different devices by metric or by name,
// never by identifier.
typedef uint64_t iree_hal_capture_counter_id_t;

// Portable meaning of a counter.
//
// Counters that share a metric other than NATIVE count the same thing in the
// same unit on every device. How the count is split and which work it includes
// can still differ; see iree_hal_capture_instance_t and
// iree_hal_capture_attribution_t.
typedef uint32_t iree_hal_capture_metric_t;
enum iree_hal_capture_metric_e {
  // Implementation-specific. The name and description are the only definition.
  IREE_HAL_CAPTURE_METRIC_NATIVE = 0u,
  // Workitems launched.
  IREE_HAL_CAPTURE_METRIC_WORKITEMS = 1u,
  // Subgroups launched.
  IREE_HAL_CAPTURE_METRIC_SUBGROUPS = 2u,
  // Instructions of every kind issued, counted once per subgroup.
  IREE_HAL_CAPTURE_METRIC_INSTRUCTIONS = 3u,
  // Vector arithmetic instructions issued, counted once per subgroup.
  IREE_HAL_CAPTURE_METRIC_VECTOR_INSTRUCTIONS = 4u,
  // Scalar arithmetic instructions issued, counted once per subgroup.
  IREE_HAL_CAPTURE_METRIC_SCALAR_INSTRUCTIONS = 5u,
  // Number of values above. Not a metric.
  IREE_HAL_CAPTURE_METRIC_COUNT,
};

// Returns the stable name of |metric|, such as "subgroups". Returns an empty
// string for NATIVE and unknown values.
IREE_API_EXPORT iree_string_view_t
iree_hal_capture_metric_name(iree_hal_capture_metric_t metric);

// Unit of a counter value.
typedef uint32_t iree_hal_capture_unit_t;
enum iree_hal_capture_unit_e {
  // Implementation-specific unit given in the description.
  IREE_HAL_CAPTURE_UNIT_NATIVE = 0u,
  // Number of events.
  IREE_HAL_CAPTURE_UNIT_COUNT = 1u,
  // Clock cycles of the measured hardware. The clock can change rate during an
  // interval, so cycles are not a time unit.
  IREE_HAL_CAPTURE_UNIT_CYCLES = 2u,
  // Bytes.
  IREE_HAL_CAPTURE_UNIT_BYTES = 3u,
  // Percentage in [0, 100].
  IREE_HAL_CAPTURE_UNIT_PERCENTAGE = 4u,
  // Nanoseconds.
  IREE_HAL_CAPTURE_UNIT_NANOSECONDS = 5u,
  // Bytes per second.
  IREE_HAL_CAPTURE_UNIT_BYTES_PER_SECOND = 6u,
};

// Storage type of a counter value.
typedef uint32_t iree_hal_capture_value_type_t;
enum iree_hal_capture_value_type_e {
  IREE_HAL_CAPTURE_VALUE_TYPE_UINT64 = 0u,
  IREE_HAL_CAPTURE_VALUE_TYPE_FLOAT64 = 1u,
};

// What each of a counter's values belongs to.
typedef uint32_t iree_hal_capture_instance_t;
enum iree_hal_capture_instance_e {
  // One value for the whole device.
  IREE_HAL_CAPTURE_INSTANCE_DEVICE = 0u,
  // One value per group of compute units that shares a dispatcher.
  IREE_HAL_CAPTURE_INSTANCE_COMPUTE_PARTITION = 1u,
  // One value per compute unit, or per pair on hardware that pairs them.
  IREE_HAL_CAPTURE_INSTANCE_COMPUTE_UNIT = 2u,
  // One value per host thread that can execute the queue family's work.
  IREE_HAL_CAPTURE_INSTANCE_HOST_WORKER = 3u,
};

// Which work can contribute to a counter's values.
typedef uint32_t iree_hal_capture_attribution_t;
enum iree_hal_capture_attribution_e {
  // Everything the device runs while the interval executes, including other
  // queues and other processes. Keep the device idle to attribute the values
  // to the interval.
  IREE_HAL_CAPTURE_ATTRIBUTION_DEVICE = 0u,
  // Only the commands inside the interval.
  IREE_HAL_CAPTURE_ATTRIBUTION_INTERVAL = 1u,
};

// Properties of one counter.
typedef uint32_t iree_hal_capture_counter_flags_t;
enum iree_hal_capture_counter_flag_bits_e {
  IREE_HAL_CAPTURE_COUNTER_FLAG_NONE = 0u,
  // The implementation compared this counter with known work on this exact
  // hardware. Without the flag the definition comes from documentation or from
  // a driver and was not checked by the implementation.
  IREE_HAL_CAPTURE_COUNTER_FLAG_VERIFIED = 1u << 0,
};

// One selectable counter. Strings are borrowed from the device.
typedef struct iree_hal_capture_counter_info_t {
  // Identifier passed to iree_hal_capture_set_create.
  iree_hal_capture_counter_id_t id;
  // Portable meaning, or NATIVE.
  iree_hal_capture_metric_t metric;
  // Unit of each value.
  iree_hal_capture_unit_t unit;
  // Storage type of each value.
  iree_hal_capture_value_type_t value_type;
  // What each value belongs to.
  iree_hal_capture_instance_t instance;
  // Which work can contribute to the values.
  iree_hal_capture_attribution_t attribution;
  // Counter properties.
  iree_hal_capture_counter_flags_t flags;
  // Number of values one interval produces.
  uint32_t value_count;
  // Name used by the implementation, such as `SQG_WAVES`.
  iree_string_view_t name;
  // Hardware block or category the counter belongs to.
  iree_string_view_t group;
  // Description of what is counted.
  iree_string_view_t description;
} iree_hal_capture_counter_info_t;

// One value of one counter instance, read as the counter's value type.
typedef union iree_hal_capture_value_t {
  uint64_t u64;
  double f64;
} iree_hal_capture_value_t;

// Enumerates the counters that command buffers of |queue_family| can capture.
//
// |out_count| receives the complete count. If |capacity| is too small the call
// returns IREE_STATUS_OUT_OF_RANGE after storing the count; pass zero capacity
// and NULL to size the storage. The order is stable. Returns
// IREE_STATUS_UNIMPLEMENTED if the family does not advertise COMMAND_CAPTURES.
// Thread-safe.
IREE_API_EXPORT iree_status_t iree_hal_capture_query_counters(
    const iree_hal_queue_family_t* queue_family, iree_host_size_t capacity,
    iree_hal_capture_counter_info_t* out_counters, iree_host_size_t* out_count);

// Returns the entry of |counters| that |name| refers to, or NULL.
//
// An implementation's own counter name takes precedence. A metric name such as
// "subgroups" selects the first counter of the metric that the implementation
// verified, or its first counter if it verified none.
IREE_API_EXPORT const iree_hal_capture_counter_info_t*
iree_hal_capture_find_counter(iree_host_size_t count,
                              const iree_hal_capture_counter_info_t* counters,
                              iree_string_view_t name);

//===----------------------------------------------------------------------===//
// iree_hal_capture_set_t
//===----------------------------------------------------------------------===//

// What a capture set records during an interval.
typedef uint32_t iree_hal_capture_kind_t;
enum iree_hal_capture_kind_e {
  // How far each selected counter advanced.
  IREE_HAL_CAPTURE_KIND_COUNTERS = 0u,
  // A native stream of execution events. The hardware can restrict the stream
  // to a few compute units, so a trace shows how sampled work executed and is
  // not a census of the interval.
  IREE_HAL_CAPTURE_KIND_EXECUTION_TRACE = 1u,
};

// Device state a capture set requires.
typedef uint32_t iree_hal_capture_set_flags_t;
enum iree_hal_capture_set_flag_bits_e {
  IREE_HAL_CAPTURE_SET_FLAG_NONE = 0u,
  // Requires the device's stable profiling clocks for the lifetime of the set.
  // This can change the speed of all work on the device, including other
  // processes. Creation returns IREE_STATUS_UNAVAILABLE while another process
  // controls the clocks and IREE_STATUS_UNIMPLEMENTED when the implementation
  // has no such control.
  IREE_HAL_CAPTURE_SET_FLAG_STABLE_CLOCKS = 1u << 0,
};

// Selection of an execution trace. Zero selects the implementation's defaults.
typedef struct iree_hal_capture_trace_params_t {
  // Bytes of trace storage for each partition, rounded up to what the hardware
  // can program. A longer trace stops when its partition is full.
  iree_device_size_t partition_length;
  // Implementation-specific choices as names and values, such as the compute
  // unit to trace. Each implementation documents its names. An unknown name
  // fails creation, so a choice is never silently ignored.
  iree_string_pair_list_t selections;
} iree_hal_capture_trace_params_t;

// Parameters of a capture set. Storage is borrowed for the call.
typedef struct iree_hal_capture_set_params_t {
  // What the set records.
  iree_hal_capture_kind_t kind;
  // Device state required while the set exists.
  iree_hal_capture_set_flags_t flags;
  // Number of entries in |counter_ids|. At least one for COUNTERS and zero for
  // every other kind.
  iree_host_size_t counter_count;
  // Distinct counters to capture together.
  const iree_hal_capture_counter_id_t* counter_ids;
  // EXECUTION_TRACE only.
  iree_hal_capture_trace_params_t trace;
} iree_hal_capture_set_params_t;

// Placement of one counter's values in decoded output.
typedef struct iree_hal_capture_set_counter_t {
  // Counter identifier.
  iree_hal_capture_counter_id_t id;
  // First of the counter's adjacent values.
  uint32_t value_offset;
  // Number of values.
  uint32_t value_count;
} iree_hal_capture_set_counter_t;

// Properties of an execution-trace set.
typedef struct iree_hal_capture_trace_info_t {
  // Name of the encoding a decoder has to understand, such as `amdgpu_att`.
  // Static storage.
  iree_string_view_t format;
  // Number of separate streams one interval produces.
  uint32_t partition_count;
  // Whether the implementation checked its trace programming on this exact
  // hardware. Otherwise the programming comes from documentation alone. The
  // trace can then be missing or wrong, and the device can fail.
  bool is_verified;
} iree_hal_capture_trace_info_t;

// Storage and layout facts fixed when the set is created.
typedef struct iree_hal_capture_set_info_t {
  // What the set records.
  iree_hal_capture_kind_t kind;
  // Flags the set was created with. All of them are in effect.
  iree_hal_capture_set_flags_t flags;
  // Number of entries in |counters|.
  iree_host_size_t counter_count;
  // Counters in requested order. Owned by the set.
  const iree_hal_capture_set_counter_t* counters;
  // Number of values decoded from one interval. Zero for a trace.
  iree_host_size_t value_count;
  // EXECUTION_TRACE only.
  iree_hal_capture_trace_info_t trace;
  // Exact length in bytes of one interval's result range.
  iree_device_size_t result_length;
  // Power-of-two alignment of the result range's offset and of its binding.
  iree_device_size_t result_alignment;
} iree_hal_capture_set_info_t;

// An immutable selection of counters that one queue family captures together,
// or of one execution trace.
//
// The set describes a measurement; it does not start one. A caller selects the
// measured work by recording iree_hal_command_buffer_begin_capture and
// iree_hal_command_buffer_end_capture around it, and owns the storage each
// execution writes. No profiling session is involved.
//
// While it exists the set holds whatever the implementation needs to record and
// execute captures: a driver's profiling lock, or stable clocks. A command
// buffer retains the sets it records. Release the set and those command buffers
// to give the device back.
//
// Counter and trace hardware belongs to the whole device. The caller orders
// submissions so that at most one capture interval of each kind executes on a
// device at a time. An implementation that can detect an overlap, or a foreign
// collector, reports it as CONTENDED when the result is decoded.
//
// Thread-safe. The device must outlive the set.
typedef struct iree_hal_capture_set_t iree_hal_capture_set_t;

// Creates a set that captures |params| on command buffers of |queue_family|.
//
// Returns IREE_STATUS_UNIMPLEMENTED for a kind the family cannot capture and
// IREE_STATUS_NOT_FOUND for a trace selection the implementation does not know
// or the device does not have.
//
// All counters are captured in one execution of the measured work. Returns
// IREE_STATUS_RESOURCE_EXHAUSTED when the hardware cannot count the selection
// at once; split it into several sets and execute the work once with each.
// Returns IREE_STATUS_NOT_FOUND for a counter the family does not have,
// IREE_STATUS_PERMISSION_DENIED when the process may not use the counters and
// IREE_STATUS_UNAVAILABLE when another client holds a prerequisite exclusively.
IREE_API_EXPORT iree_status_t
iree_hal_capture_set_create(const iree_hal_queue_family_t* queue_family,
                            const iree_hal_capture_set_params_t* params,
                            iree_hal_capture_set_t** out_capture_set);

// Retains the given |capture_set| for the caller.
IREE_API_EXPORT void iree_hal_capture_set_retain(
    iree_hal_capture_set_t* capture_set);

// Releases the given |capture_set| from the caller.
IREE_API_EXPORT void iree_hal_capture_set_release(
    iree_hal_capture_set_t* capture_set);

// Returns the queue family whose command buffers can record |capture_set|.
IREE_API_EXPORT const iree_hal_queue_family_t*
iree_hal_capture_set_queue_family(const iree_hal_capture_set_t* capture_set);

// Returns the immutable storage and layout facts of |capture_set|.
IREE_API_EXPORT const iree_hal_capture_set_info_t* iree_hal_capture_set_info(
    const iree_hal_capture_set_t* capture_set);

// Behavior of one recorded capture interval.
typedef uint32_t iree_hal_capture_flags_t;
enum iree_hal_capture_flag_bits_e {
  IREE_HAL_CAPTURE_FLAG_NONE = 0u,
  // Lets an execution leave the target's binding-table slot without a buffer.
  // That execution runs the enclosed commands without capturing them and
  // writes no result. A reusable command buffer can then measure selected
  // executions only. Requires a binding-table target whose slot is used by
  // nothing but optional capture targets.
  IREE_HAL_CAPTURE_FLAG_OPTIONAL_TARGET = 1u << 0,
};

// Observations about one decoded interval.
typedef uint32_t iree_hal_capture_result_flags_t;
enum iree_hal_capture_result_flag_bits_e {
  IREE_HAL_CAPTURE_RESULT_FLAG_NONE = 0u,
  // Another capture or collector used the same hardware around this interval.
  // The result may include its work or lose events to its programming.
  IREE_HAL_CAPTURE_RESULT_FLAG_CONTENDED = 1u << 0,
};

// Decodes the counters one executed interval wrote.
//
// |result| is a host view of exactly |result_length| bytes at eight-byte
// alignment, read after the execution completed successfully. |out_values|
// receives |value_count| entries in the order given by the set's counters.
//
// Returns IREE_STATUS_DATA_LOSS when the bytes are not a complete result of
// this set. A caller that reuses result storage clears it between executions if
// it wants a missing write detected; otherwise the previous result decodes
// again. Thread-safe.
IREE_API_EXPORT iree_status_t iree_hal_capture_set_decode(
    const iree_hal_capture_set_t* capture_set, iree_const_byte_span_t result,
    iree_host_size_t value_capacity, iree_hal_capture_value_t* out_values,
    iree_hal_capture_result_flags_t* out_flags);

// Observations about one partition of an execution trace.
typedef uint32_t iree_hal_capture_trace_partition_flags_t;
enum iree_hal_capture_trace_partition_flag_bits_e {
  IREE_HAL_CAPTURE_TRACE_PARTITION_FLAG_NONE = 0u,
  // The storage filled. Later execution is missing.
  IREE_HAL_CAPTURE_TRACE_PARTITION_FLAG_TRUNCATED = 1u << 0,
  // The hardware reported an error or did not finish. The bytes can be damaged
  // or end early.
  IREE_HAL_CAPTURE_TRACE_PARTITION_FLAG_INCOMPLETE = 1u << 1,
};

// One stream of a decoded execution trace.
typedef struct iree_hal_capture_trace_partition_t {
  // Hardware unit that produced the stream, such as a shader engine index.
  uint32_t ordinal;
  // Observations about the stream.
  iree_hal_capture_trace_partition_flags_t flags;
  // First byte of the stream in the interval's result.
  iree_device_size_t offset;
  // Bytes of the stream. Zero when the hardware wrote nothing.
  iree_device_size_t length;
  // Events the hardware dropped because it could not write them in time.
  uint64_t dropped_count;
} iree_hal_capture_trace_partition_t;

// Locates the streams of the execution trace one executed interval wrote.
//
// Requirements on |result| and the DATA_LOSS rule are those of
// iree_hal_capture_set_decode. |out_partitions| receives |partition_count|
// entries by ascending ordinal. The streams stay in |result| in the format the
// set's info names; the HAL does not interpret them. Thread-safe.
IREE_API_EXPORT iree_status_t iree_hal_capture_set_decode_trace(
    const iree_hal_capture_set_t* capture_set, iree_const_byte_span_t result,
    iree_host_size_t partition_capacity,
    iree_hal_capture_trace_partition_t* out_partitions,
    iree_hal_capture_result_flags_t* out_flags);

//===----------------------------------------------------------------------===//
// iree_hal_capture_set_t implementation details
//===----------------------------------------------------------------------===//

typedef struct iree_hal_capture_set_vtable_t {
  // Releases native prerequisites and storage. Failure to restore device state
  // is not reportable here; implementations log it.
  void(IREE_API_PTR* destroy)(iree_hal_capture_set_t* capture_set);

  // Receives a range and capacity already validated against the set's info.
  // Each set is decoded by the method of its kind; the other may be NULL.
  iree_status_t(IREE_API_PTR* decode)(
      const iree_hal_capture_set_t* capture_set, iree_const_byte_span_t result,
      iree_hal_capture_value_t* out_values,
      iree_hal_capture_result_flags_t* out_flags);
  iree_status_t(IREE_API_PTR* decode_trace)(
      const iree_hal_capture_set_t* capture_set, iree_const_byte_span_t result,
      iree_hal_capture_trace_partition_t* out_partitions,
      iree_hal_capture_result_flags_t* out_flags);
} iree_hal_capture_set_vtable_t;
IREE_HAL_ASSERT_VTABLE_LAYOUT(iree_hal_capture_set_vtable_t);

struct iree_hal_capture_set_t {
  iree_hal_resource_t resource;
  // Borrowed from the device, which outlives the set.
  const iree_hal_queue_family_t* queue_family;
  // Immutable after creation. Counter storage is owned by the implementation.
  iree_hal_capture_set_info_t info;
};

// Initializes the base of an implementation's capture set.
IREE_API_EXPORT void iree_hal_capture_set_initialize(
    const iree_hal_queue_family_t* queue_family,
    const iree_hal_capture_set_info_t* info,
    const iree_hal_capture_set_vtable_t* vtable,
    iree_hal_capture_set_t* out_capture_set);

IREE_API_EXPORT void iree_hal_capture_set_destroy(
    iree_hal_capture_set_t* capture_set);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_CAPTURE_H_
