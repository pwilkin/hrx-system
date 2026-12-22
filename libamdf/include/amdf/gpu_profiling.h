// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef AMDF_GPU_PROFILING_H_
#define AMDF_GPU_PROFILING_H_

#include "amdf/base.h"

/// First version exposing PM4 hardware counters and the stable-clock lease.
#define AMDF_GPU_PROFILING_EXTENSION_VERSION_1 1u

/// Adds PM4 thread traces.
#define AMDF_GPU_PROFILING_EXTENSION_VERSION_2 2u

/// Most recent GPU profiling extension described by this header.
#define AMDF_GPU_PROFILING_EXTENSION_VERSION_LATEST \
  AMDF_GPU_PROFILING_EXTENSION_VERSION_2

/// An `amdf_gpu_counter_layout_t` output structure.
#define AMDF_STRUCTURE_TYPE_GPU_COUNTER_LAYOUT \
  ((amdf_structure_type_t)0x00050001u)

/// An `amdf_gpu_trace_selection_t` input structure.
#define AMDF_STRUCTURE_TYPE_GPU_TRACE_SELECTION \
  ((amdf_structure_type_t)0x00050002u)

/// An `amdf_gpu_trace_layout_t` output structure.
#define AMDF_STRUCTURE_TYPE_GPU_TRACE_LAYOUT \
  ((amdf_structure_type_t)0x00050003u)

/// Semantic identity of one hardware counter.
///
/// An identity names what is counted. The native event number that counts it
/// differs between GPU generations and is reported with each device's catalog.
typedef uint32_t amdf_gpu_counter_id_t;
enum amdf_gpu_counter_id_e {
  /// No counter. Never enumerated and never accepted.
  AMDF_GPU_COUNTER_ID_NONE = 0,
  /// Waves launched.
  AMDF_GPU_COUNTER_ID_SQG_WAVES = 1,
  /// Waves launched with 32 lanes.
  AMDF_GPU_COUNTER_ID_SQG_WAVES_32 = 2,
  /// Waves launched with 64 lanes.
  AMDF_GPU_COUNTER_ID_SQG_WAVES_64 = 3,
  /// Workitems launched.
  AMDF_GPU_COUNTER_ID_SQG_ITEMS = 4,
  /// Shader clocks with at least one wave resident in the shader engine.
  AMDF_GPU_COUNTER_ID_SQG_BUSY_CYCLES = 5,
  /// Shader clocks summed over the resident waves of the shader engine.
  AMDF_GPU_COUNTER_ID_SQG_WAVE_CYCLES = 6,
  /// Shader clocks elapsed while counting.
  AMDF_GPU_COUNTER_ID_SQG_CYCLES = 7,
  /// Waves saved by a compute context switch.
  AMDF_GPU_COUNTER_ID_SQG_WAVES_SAVED = 8,
  /// Waves launched, counted in each workgroup processor.
  AMDF_GPU_COUNTER_ID_SQ_WAVES = 9,
  /// Vector ALU instructions issued, counted in each workgroup processor.
  AMDF_GPU_COUNTER_ID_SQ_INSTS_VALU = 10,
  /// Scalar ALU instructions issued, counted in each workgroup processor.
  AMDF_GPU_COUNTER_ID_SQ_INSTS_SALU = 11,
  /// Instructions of every type issued, counted in each workgroup processor.
  AMDF_GPU_COUNTER_ID_SQ_INSTS_ALL = 12,
};

/// Hardware instance that owns one counter value.
typedef uint32_t amdf_gpu_counter_scope_t;
enum amdf_gpu_counter_scope_e {
  /// One value per shader engine.
  AMDF_GPU_COUNTER_SCOPE_SHADER_ENGINE = 1,
  /// One value per active workgroup processor.
  AMDF_GPU_COUNTER_SCOPE_WORKGROUP_PROCESSOR = 2,
};

/// Unit of one counter value.
typedef uint32_t amdf_gpu_counter_unit_t;
enum amdf_gpu_counter_unit_e {
  /// Number of events.
  AMDF_GPU_COUNTER_UNIT_COUNT = 1,
  /// Shader-clock cycles. The shader clock varies with device clock policy;
  /// this is not a time unit.
  AMDF_GPU_COUNTER_UNIT_SHADER_CYCLES = 2,
};

/// Properties of one counter on one device.
typedef uint32_t amdf_gpu_counter_flags_t;
enum amdf_gpu_counter_flag_bits_e {
  /// The command sequences ran on this exact GFX IP stepping and this event
  /// matched the count predicted from a known workload. Without this flag the
  /// registers and event numbers are transcribed from register databases and
  /// have never been checked on this stepping.
  AMDF_GPU_COUNTER_FLAG_VERIFIED = 1u << 0,
};

/// One selectable counter of a device.
typedef struct amdf_gpu_counter_info_t {
  /// Semantic identity passed to device_query_counter_layout.
  amdf_gpu_counter_id_t id;
  /// Hardware instance that owns each value.
  amdf_gpu_counter_scope_t scope;
  /// Unit of each value.
  amdf_gpu_counter_unit_t unit;
  /// Properties established for this device.
  amdf_gpu_counter_flags_t flags;
  /// Values one interval produces on this device, one per hardware instance.
  uint32_t instance_count;
  /// Significant bits of the native counter. A value is a difference modulo
  /// 2^bit_count: an interval containing more events than that is
  /// indistinguishable from a shorter one.
  uint32_t bit_count;
  /// Counters of this scope that one layout can hold.
  uint32_t simultaneous_count;
  /// Native event number programmed for this counter on this device.
  uint32_t native_event;
  /// Null-terminated native name such as `SQG_WAVES`, stored in the providing
  /// library for as long as it is loaded.
  const char* name;
  /// Null-terminated name of the native hardware block, with the same lifetime.
  const char* block_name;
  /// Null-terminated description of the counted event, with the same lifetime.
  const char* description;
} amdf_gpu_counter_info_t;

/// Counters that fit one layout, over all scopes.
#define AMDF_GPU_COUNTER_LAYOUT_COUNTER_CAPACITY 12u
/// Workgroup processors addressable by one layout.
#define AMDF_GPU_COUNTER_LAYOUT_PROCESSOR_CAPACITY 64u

/// One selected counter and its values in decoded output.
typedef struct amdf_gpu_counter_selection_t {
  /// Semantic identity.
  amdf_gpu_counter_id_t id;
  /// Native event number programmed for the counter.
  uint32_t native_event;
  /// First of this counter's adjacent values in decoded output.
  uint32_t value_offset;
  /// Number of adjacent values: one per hardware instance, in shader-engine
  /// order or in the order of the layout's `processors`.
  uint32_t value_count;
  /// Hardware instance that owns each value.
  amdf_gpu_counter_scope_t scope;
  /// Counter slot assigned within the native block.
  uint32_t slot;
} amdf_gpu_counter_selection_t;

/// Physical coordinates of one sampled workgroup processor.
typedef struct amdf_gpu_counter_processor_t {
  /// Shader-engine index.
  uint8_t shader_engine;
  /// Shader-array index within the engine.
  uint8_t shader_array;
  /// Physical workgroup-processor index within the array. Harvested
  /// processors are absent, so indices can have gaps.
  uint8_t workgroup_processor;
  /// Reserved; zero.
  uint8_t reserved;
} amdf_gpu_counter_processor_t;

/// Native command sequences of one counter layout.
///
/// A series of intervals takes OPEN once, then START, the measured commands and
/// SAMPLE for each interval, and CLOSE once, in that order on one PM4 queue.
/// Every interval has its own sample. Commands between a SAMPLE and the next
/// START are not measured. The caller places the sequences, and with them
/// chooses which work an interval covers.
///
/// No sequence waits for compute work. The caller waits for the queue's earlier
/// compute work, for example with CS_PARTIAL_FLUSH, before OPEN, START and
/// SAMPLE. The sequences post their memory writes: a later confirmed write on
/// the same queue has to complete before anything makes the records visible to
/// a reader or announces them.
typedef uint32_t amdf_gpu_counter_sequence_t;
enum amdf_gpu_counter_sequence_e {
  /// Records the counter registers another collector may have left, programs
  /// this selection and enables counting for this queue. The address is the
  /// state record.
  AMDF_GPU_COUNTER_SEQUENCE_OPEN = 0,
  /// Starts every counter from zero. The address is ignored.
  AMDF_GPU_COUNTER_SEQUENCE_START = 1,
  /// Latches the running counters and copies them. The address is the sample.
  AMDF_GPU_COUNTER_SEQUENCE_SAMPLE = 2,
  /// Stops counting, clears this queue's enable and returns every register the
  /// layout programmed to its reset default. The address is ignored.
  AMDF_GPU_COUNTER_SEQUENCE_CLOSE = 3,
  /// Number of sequences.
  AMDF_GPU_COUNTER_SEQUENCE_COUNT = 4,
};

/// Exact storage one sequence needs.
typedef struct amdf_gpu_counter_sequence_info_t {
  /// DWORDs written by counter_layout_encode.
  uint32_t word_count;
  /// Addresses in those DWORDs that depend on the sequence's address.
  uint32_t relocation_count;
} amdf_gpu_counter_sequence_info_t;

/// One address inside an encoded sequence.
///
/// DWORDs `word_offset` and `word_offset + 1` hold the low and high half of
/// `address + byte_offset`, where `address` is the one given to
/// counter_layout_encode. A caller can encode against address zero once and
/// patch these pairs for each invocation.
typedef struct amdf_gpu_counter_relocation_t {
  /// First of the two address DWORDs.
  uint32_t word_offset;
  /// Byte offset added to the sequence's address.
  uint32_t byte_offset;
} amdf_gpu_counter_relocation_t;

/// Immutable plan for one simultaneous counter selection on one device.
///
/// The record is a plain value: it owns nothing, refers to nothing and can be
/// copied, stored and used from any thread. It stays valid for every device
/// with the same GFX IP version and shader topology. Callers read the fields
/// and never modify them.
typedef struct amdf_gpu_counter_layout_t {
  /// Must be `AMDF_STRUCTURE_TYPE_GPU_COUNTER_LAYOUT`.
  amdf_structure_type_t type;
  /// Caller record size; initialize to `sizeof(amdf_gpu_counter_layout_t)`.
  uint32_t structure_size;
  /// Optional output extension chain. No extensions are defined.
  void* next;
  /// Selected counters in the order the caller requested them.
  uint32_t counter_count;
  /// Values decoded from one interval, over all counters and instances.
  uint32_t value_count;
  /// Bytes of the state record OPEN writes.
  uint32_t state_byte_length;
  /// Bytes of one sample.
  uint32_t sample_byte_length;
  /// Power-of-two alignment of state-record and sample addresses.
  uint32_t address_alignment;
  /// Shader engines sampled, each in index order.
  uint32_t shader_engine_count;
  /// Workgroup processors sampled; zero without a counter of that scope.
  uint32_t processor_count;
  /// Native register table selected for the device.
  uint32_t native_target;
  /// Storage needed by each sequence, indexed by amdf_gpu_counter_sequence_t.
  amdf_gpu_counter_sequence_info_t sequences[AMDF_GPU_COUNTER_SEQUENCE_COUNT];
  /// The first `counter_count` entries describe the selection.
  amdf_gpu_counter_selection_t
      counters[AMDF_GPU_COUNTER_LAYOUT_COUNTER_CAPACITY];
  /// The first `processor_count` entries give each value's physical processor.
  amdf_gpu_counter_processor_t
      processors[AMDF_GPU_COUNTER_LAYOUT_PROCESSOR_CAPACITY];
} amdf_gpu_counter_layout_t;

/// Observations about one decoded interval.
typedef uint32_t amdf_gpu_counter_decode_flags_t;
enum amdf_gpu_counter_decode_flag_bits_e {
  /// The counter registers were not at their reset defaults when OPEN ran.
  /// Another collector was active or left them programmed. The values can
  /// include its reprogramming and do not establish this selection's counts.
  AMDF_GPU_COUNTER_DECODE_FLAG_FOREIGN_STATE = 1u << 0,
  /// A shader engine had not confirmed a sample when its results were read, or
  /// another collector reprogrammed it at that moment. The values can be older
  /// than the sample and must not be used.
  AMDF_GPU_COUNTER_DECODE_FLAG_UNSYNCHRONIZED = 1u << 1,
};

/// Shader engines addressable by one trace layout.
#define AMDF_GPU_TRACE_LAYOUT_ENGINE_CAPACITY 8u

/// Selects the first active workgroup processor of each traced shader engine.
#define AMDF_GPU_TRACE_PROCESSOR_FIRST_ACTIVE UINT32_MAX

/// Shortest trace buffer of one shader engine in bytes.
#define AMDF_GPU_TRACE_MINIMUM_ENGINE_BYTE_LENGTH UINT64_C(0x20000)
/// Longest trace buffer of one shader engine in bytes.
#define AMDF_GPU_TRACE_MAXIMUM_ENGINE_BYTE_LENGTH UINT64_C(0x1ffff000)
/// Granularity of a shader engine's trace buffer in bytes.
#define AMDF_GPU_TRACE_ENGINE_BYTE_LENGTH_GRANULARITY UINT64_C(0x1000)

/// What a thread trace observes.
///
/// The hardware traces one SIMD of one workgroup processor of shader array zero
/// in each selected shader engine. A trace is a sample of the waves that ran
/// there. It is not a census of a dispatch.
typedef struct amdf_gpu_trace_selection_t {
  /// Must be `AMDF_STRUCTURE_TYPE_GPU_TRACE_SELECTION`.
  amdf_structure_type_t type;
  /// Caller record size; initialize to `sizeof(amdf_gpu_trace_selection_t)`.
  uint32_t structure_size;
  /// Optional input extension chain. No extensions are defined.
  const void* next;
  /// Shader engines to trace, one bit per engine index. Zero selects every
  /// engine in which the requested workgroup processor is active.
  uint32_t shader_engine_mask;
  /// Physical workgroup-processor index within shader array zero, or
  /// `AMDF_GPU_TRACE_PROCESSOR_FIRST_ACTIVE`.
  uint32_t workgroup_processor;
  /// SIMD index within the workgroup processor.
  uint32_t simd;
  /// Reserved; zero.
  uint32_t reserved;
  /// Bytes of trace storage for each selected shader engine.
  uint64_t engine_byte_length;
} amdf_gpu_trace_selection_t;

/// Native command sequences of one trace layout.
///
/// START, the traced commands and STOP run in that order on one PM4 queue. The
/// hardware traces only waves of the process that owns the queue.
typedef uint32_t amdf_gpu_trace_sequence_t;
enum amdf_gpu_trace_sequence_e {
  /// Waits for earlier compute work on this queue, records the trace control
  /// another collector may have left, programs one buffer per selected shader
  /// engine and enables tracing for this queue.
  AMDF_GPU_TRACE_SEQUENCE_START = 0,
  /// Waits for the traced compute work, finishes the trace, waits until the
  /// hardware has written every buffer, turns tracing off and records each
  /// engine's outcome.
  AMDF_GPU_TRACE_SEQUENCE_STOP = 1,
  /// Number of sequences.
  AMDF_GPU_TRACE_SEQUENCE_COUNT = 2,
};

/// Exact storage one trace sequence needs.
typedef struct amdf_gpu_trace_sequence_info_t {
  /// DWORDs written by trace_layout_encode.
  uint32_t word_count;
  /// DWORDs among them that depend on the storage address.
  uint32_t relocation_count;
} amdf_gpu_trace_sequence_info_t;

/// One DWORD of an encoded trace sequence that depends on the storage address.
///
/// The DWORD holds `base + (uint32_t)((address + byte_offset) >> shift)`, where
/// `address` is the one given to trace_layout_encode. Trace registers take page
/// numbers, and some share a DWORD with other fields, so a relocation covers a
/// single DWORD and an address in memory takes two of them.
typedef struct amdf_gpu_trace_relocation_t {
  /// DWORD to replace.
  uint32_t word_offset;
  /// Right shift applied to the 64-bit address.
  uint32_t shift;
  /// Value added after the shift.
  uint32_t base;
  /// Reserved; zero.
  uint32_t reserved;
  /// Byte offset added to the storage address.
  uint64_t byte_offset;
} amdf_gpu_trace_relocation_t;

/// Properties of one trace layout.
typedef uint32_t amdf_gpu_trace_layout_flags_t;
enum amdf_gpu_trace_layout_flag_bits_e {
  /// The command sequences ran on this exact GFX IP stepping and a trace
  /// decoder accepted the result. Without this flag the registers and control
  /// values are transcribed from register databases and have never been checked
  /// on this stepping. STOP waits for the hardware on the queue, so a wrong
  /// value can also stall it.
  AMDF_GPU_TRACE_LAYOUT_FLAG_VERIFIED = 1u << 0,
};

/// One traced shader engine.
typedef struct amdf_gpu_trace_engine_t {
  /// Shader-engine index.
  uint32_t shader_engine;
  /// Physical workgroup-processor index traced in shader array zero.
  uint32_t workgroup_processor;
  /// First byte of the engine's trace buffer in the storage.
  uint64_t byte_offset;
} amdf_gpu_trace_engine_t;

/// Immutable plan for one thread trace on one device.
///
/// The record is a plain value with the lifetime and threading rules of
/// amdf_gpu_counter_layout_t.
typedef struct amdf_gpu_trace_layout_t {
  /// Must be `AMDF_STRUCTURE_TYPE_GPU_TRACE_LAYOUT`.
  amdf_structure_type_t type;
  /// Caller record size; initialize to `sizeof(amdf_gpu_trace_layout_t)`.
  uint32_t structure_size;
  /// Optional output extension chain. No extensions are defined.
  void* next;
  /// Properties established for this device.
  amdf_gpu_trace_layout_flags_t flags;
  /// Native register table selected for the device.
  uint32_t native_target;
  /// SIMD index traced in each workgroup processor.
  uint32_t simd;
  /// Raw token selection programmed into every engine.
  uint32_t token_mask;
  /// Bytes of storage one trace needs, over all engines.
  uint64_t storage_byte_length;
  /// Bytes of each engine's trace buffer within the storage.
  uint64_t engine_byte_length;
  /// Power-of-two alignment of the storage address.
  uint32_t address_alignment;
  /// Number of traced shader engines.
  uint32_t engine_count;
  /// Storage needed by each sequence, indexed by amdf_gpu_trace_sequence_t.
  amdf_gpu_trace_sequence_info_t sequences[AMDF_GPU_TRACE_SEQUENCE_COUNT];
  /// The first `engine_count` entries describe the traced engines in ascending
  /// order.
  amdf_gpu_trace_engine_t engines[AMDF_GPU_TRACE_LAYOUT_ENGINE_CAPACITY];
} amdf_gpu_trace_layout_t;

/// Observations about one engine's trace.
typedef uint32_t amdf_gpu_trace_result_flags_t;
enum amdf_gpu_trace_result_flag_bits_e {
  /// The hardware reported that it finished the trace.
  AMDF_GPU_TRACE_RESULT_FLAG_FINISHED = 1u << 0,
  /// The buffer filled. Later execution is not in the trace.
  AMDF_GPU_TRACE_RESULT_FLAG_BUFFER_FULL = 1u << 1,
  /// The hardware reported an error while writing the buffer.
  AMDF_GPU_TRACE_RESULT_FLAG_WRITE_ERROR = 1u << 2,
  /// Tracing was already on when START ran. Another collector was active, and
  /// either trace can be damaged.
  AMDF_GPU_TRACE_RESULT_FLAG_FOREIGN_STATE = 1u << 3,
};

/// Outcome of one traced shader engine.
typedef struct amdf_gpu_trace_result_t {
  /// Bytes the hardware wrote from the start of the engine's buffer.
  uint64_t byte_length;
  /// Tokens the hardware dropped because it could not write them in time.
  uint32_t dropped_count;
  /// Raw trace status register after the trace stopped.
  uint32_t native_status;
  /// Observations about the trace.
  amdf_gpu_trace_result_flags_t flags;
  /// Reserved; zero.
  uint32_t reserved;
} amdf_gpu_trace_result_t;

/// Host-held request for the device's stable profiling clocks.
typedef struct amdf_gpu_clock_lease_t amdf_gpu_clock_lease_t;

/// Hardware counters, thread traces and profiling clock policy of GPU devices.
///
/// The extension describes and encodes; it owns no queue, no result storage
/// and no session. The caller places the encoded commands in its own PM4
/// streams, allocates the samples, orders completion and visibility, and
/// decodes after the ending sample has retired. No ordinary submission or
/// queue path changes because this extension exists.
///
/// Counter and trace registers are shared by the whole device. Nothing here
/// reserves them: another process, another queue or another API such as Vulkan
/// performance queries can reprogram them during an interval. The caller
/// serializes its own intervals over all queues of a device. FOREIGN_STATE
/// reports what was visible when an interval started. The Linux driver's
/// profiler ownership request is not used, because it needs CAP_PERFMON and
/// changes the queues of every other process.
///
/// The hardware counts a queue only while that queue's own enable is set. START
/// sets it and STOP clears it. Queues that are not between START and STOP
/// contribute nothing to shader-engine and workgroup-processor counters.
typedef struct amdf_gpu_profiling_api_t {
  /// Size in bytes of this table version.
  uint32_t structure_size;
  /// GPU profiling extension version implemented by this table.
  uint32_t extension_version;

  /// Lists the counters that PM4 command streams can sample on `device`.
  ///
  /// `out_count` receives the complete count. Zero `capacity` queries only the
  /// count, and `out_infos` may then be `NULL`. A smaller nonzero capacity
  /// receives a prefix and returns `BUFFER_TOO_SMALL`. A device whose
  /// generation has no register table, or whose provider cannot report shader
  /// topology, returns `UNSUPPORTED` and leaves both outputs unchanged. The
  /// order is stable for a library build. Thread-safe; allocates nothing and
  /// may enter the driver.
  amdf_status_t(AMDF_CALL* device_enumerate_counters)(
      amdf_device_t* device, uint32_t capacity,
      amdf_gpu_counter_info_t* out_infos, uint32_t* out_count);

  /// Plans simultaneous counting of `counter_count` distinct counters.
  ///
  /// Returns `NOT_FOUND` for a counter the device does not list,
  /// `INVALID_ARGUMENT` for an empty or repeated selection and
  /// `RESOURCE_EXHAUSTED` when a scope holds more counters than its hardware
  /// slots. A caller that wants more counters builds several layouts and runs
  /// the measured work once with each. The caller initializes `out_layout`'s
  /// header; failure leaves it unchanged. Thread-safe; allocates nothing and
  /// may enter the driver.
  amdf_status_t(AMDF_CALL* device_query_counter_layout)(
      amdf_device_t* device, uint32_t counter_count,
      const amdf_gpu_counter_id_t* counter_ids,
      amdf_gpu_counter_layout_t* out_layout);

  /// Encodes one sequence as complete PM4 packets.
  ///
  /// `address` is the GPU address of the state record or sample the sequence
  /// writes, aligned to the layout's `address_alignment`. The destination needs
  /// device write access through retirement of the sequence. `word_capacity`
  /// must cover the sequence's `word_count`; otherwise the call returns
  /// `BUFFER_TOO_SMALL` and writes nothing. Every DWORD of the sequence is
  /// written once. Each sequence begins with a two-DWORD-or-longer packet and
  /// can be disabled as a whole by overwriting its first DWORD with a type-3
  /// NOP header covering `word_count`. Thread-safe; enters no driver.
  amdf_status_t(AMDF_CALL* counter_layout_encode)(
      const amdf_gpu_counter_layout_t* layout,
      amdf_gpu_counter_sequence_t sequence, uint64_t address,
      uint32_t word_capacity, uint32_t* out_words);

  /// Lists every address in one encoded sequence, in ascending word order.
  ///
  /// `capacity` must cover the sequence's `relocation_count`; otherwise the
  /// call returns `BUFFER_TOO_SMALL` and writes nothing. Thread-safe; enters no
  /// driver.
  amdf_status_t(AMDF_CALL* counter_layout_query_relocations)(
      const amdf_gpu_counter_layout_t* layout,
      amdf_gpu_counter_sequence_t sequence, uint32_t capacity,
      amdf_gpu_counter_relocation_t* out_relocations);

  /// Converts the retired sample of one interval to event counts.
  ///
  /// `sample` is a host view of the sample, made visible by the caller after
  /// SAMPLE retired. `state` is the record of the OPEN that preceded it, or
  /// `NULL` to skip that check. `out_values` receives the layout's
  /// `value_count` counts and `out_flags` the observations about the interval.
  /// The function cannot tell whether a sample was written; the caller tracks
  /// completion. Inputs need DWORD alignment. Thread-safe; enters no driver.
  amdf_status_t(AMDF_CALL* counter_layout_decode)(
      const amdf_gpu_counter_layout_t* layout, const void* state,
      const void* sample, uint32_t value_capacity, uint64_t* out_values,
      amdf_gpu_counter_decode_flags_t* out_flags);

  /// Requests the device's peak clocks for profiling.
  ///
  /// Counter clocks of some blocks are gated under the automatic power policy,
  /// and shader clocks vary with load. This request turns gating off and holds
  /// the highest clocks until the lease is destroyed, so profiled work runs at
  /// about its ordinary speed. The device can still lower the clocks at a power
  /// or temperature limit. The setting is device-wide: it applies to every
  /// process on the device and raises its idle power. The driver admits one
  /// holder per device; while another process or lease holds a stable state the
  /// call returns the native error and leaves `out_lease` unchanged, and the
  /// caller decides whether to measure under the policy already in effect. The
  /// device outlives the lease. Returns `UNSUPPORTED` when the provider has no
  /// such request. Allocates and enters the driver.
  amdf_status_t(AMDF_CALL* clock_lease_create)(
      amdf_device_t* device, amdf_gpu_clock_lease_t** out_lease);

  /// Restores the previous clock policy and releases `lease`.
  ///
  /// The caller retires work that depends on the clocks first. Failure keeps
  /// the lease live and may be retried.
  amdf_status_t(AMDF_CALL* clock_lease_destroy)(amdf_gpu_clock_lease_t* lease);

  /// Plans a thread trace of `selection`. Available since version 2.
  ///
  /// Returns `UNSUPPORTED` when the device's generation has no register table
  /// or its provider cannot report shader topology, `NOT_FOUND` when a selected
  /// shader engine or its workgroup processor does not exist, and
  /// `INVALID_ARGUMENT` for a SIMD index or buffer length the hardware cannot
  /// program. The caller initializes both headers; failure leaves `out_layout`
  /// unchanged. Thread-safe; allocates nothing and may enter the driver.
  amdf_status_t(AMDF_CALL* device_query_trace_layout)(
      amdf_device_t* device, const amdf_gpu_trace_selection_t* selection,
      amdf_gpu_trace_layout_t* out_layout);

  /// Encodes one trace sequence as complete PM4 packets. Available since
  /// version 2.
  ///
  /// `address` is the GPU address of the trace storage, aligned to the layout's
  /// `address_alignment` and below 2^48. The storage needs device write access
  /// from the start of START through retirement of STOP. Capacity, single
  /// writes, threading and disabling a sequence with one NOP header follow
  /// counter_layout_encode.
  amdf_status_t(AMDF_CALL* trace_layout_encode)(
      const amdf_gpu_trace_layout_t* layout, amdf_gpu_trace_sequence_t sequence,
      uint64_t address, uint32_t word_capacity, uint32_t* out_words);

  /// Lists every address-dependent DWORD of one encoded trace sequence, in
  /// ascending order. Available since version 2.
  ///
  /// `capacity` must cover the sequence's `relocation_count`; otherwise the
  /// call returns `BUFFER_TOO_SMALL` and writes nothing. Thread-safe; enters no
  /// driver.
  amdf_status_t(AMDF_CALL* trace_layout_query_relocations)(
      const amdf_gpu_trace_layout_t* layout, amdf_gpu_trace_sequence_t sequence,
      uint32_t capacity, amdf_gpu_trace_relocation_t* out_relocations);

  /// Reads the outcome of each traced engine. Available since version 2.
  ///
  /// `address` is the address given to trace_layout_encode, and `storage` the
  /// host view of the same bytes, made visible by the caller after STOP
  /// retired. `out_results` receives one entry per traced engine in layout
  /// order. The trace bytes stay in the engine's buffer in the storage; their
  /// encoding belongs to a trace decoder. The function cannot tell whether STOP
  /// ran; the caller tracks completion. `storage` needs DWORD alignment.
  /// Thread-safe; enters no driver.
  amdf_status_t(AMDF_CALL* trace_layout_decode)(
      const amdf_gpu_trace_layout_t* layout, uint64_t address,
      const void* storage, uint32_t result_capacity,
      amdf_gpu_trace_result_t* out_results);
} amdf_gpu_profiling_api_t;

#endif  // AMDF_GPU_PROFILING_H_
