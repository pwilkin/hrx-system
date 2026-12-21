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

/// Most recent GPU profiling extension described by this header.
#define AMDF_GPU_PROFILING_EXTENSION_VERSION_LATEST \
  AMDF_GPU_PROFILING_EXTENSION_VERSION_1

/// An `amdf_gpu_counter_layout_t` output structure.
#define AMDF_STRUCTURE_TYPE_GPU_COUNTER_LAYOUT \
  ((amdf_structure_type_t)0x00050001u)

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
/// Counting an interval takes START, SAMPLE_BEGIN, the measured commands,
/// SAMPLE_END and STOP, in that order on one PM4 queue. Between START and STOP
/// a caller may place several disjoint SAMPLE_BEGIN/SAMPLE_END pairs, each with
/// its own two samples. The caller places the sequences, and with them chooses
/// which work an interval covers.
typedef uint32_t amdf_gpu_counter_sequence_t;
enum amdf_gpu_counter_sequence_e {
  /// Waits for earlier compute work on this queue, records the counter
  /// registers another collector may have left, programs the selection, enables
  /// counting for this queue and starts every counter from zero. The address is
  /// the state record.
  AMDF_GPU_COUNTER_SEQUENCE_START = 0,
  /// Waits for earlier compute work, latches the running counters and copies
  /// them. The address is the beginning sample.
  AMDF_GPU_COUNTER_SEQUENCE_SAMPLE_BEGIN = 1,
  /// Waits for the measured compute work, latches the counters and copies
  /// them. The address is the ending sample.
  AMDF_GPU_COUNTER_SEQUENCE_SAMPLE_END = 2,
  /// Stops counting, clears this queue's enable and returns every register the
  /// layout programmed to its reset default. The address is ignored.
  AMDF_GPU_COUNTER_SEQUENCE_STOP = 3,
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
  /// Bytes of the state record START writes.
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
  /// The counter registers were not at their reset defaults when START ran.
  /// Another collector was active or left them programmed. The values can
  /// include its reprogramming and do not establish this selection's counts.
  AMDF_GPU_COUNTER_DECODE_FLAG_FOREIGN_STATE = 1u << 0,
  /// A shader engine had not confirmed a sample when its results were read, or
  /// another collector reprogrammed it at that moment. The values can be older
  /// than the sample and must not be used.
  AMDF_GPU_COUNTER_DECODE_FLAG_UNSYNCHRONIZED = 1u << 1,
};

/// Host-held request for the device's stable profiling clocks.
typedef struct amdf_gpu_clock_lease_t amdf_gpu_clock_lease_t;

/// Hardware counters and profiling clock policy of GPU devices.
///
/// The extension describes and encodes; it owns no queue, no result storage
/// and no session. The caller places the encoded commands in its own PM4
/// streams, allocates the samples, orders completion and visibility, and
/// decodes after the ending sample has retired. No ordinary submission or
/// queue path changes because this extension exists.
///
/// Counter registers are shared by the whole device. Nothing here reserves
/// them: another process, another queue or another API such as Vulkan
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

  /// Converts one interval's retired samples to event counts.
  ///
  /// `begin_sample` and `end_sample` are host views of the two samples, made
  /// visible by the caller after SAMPLE_END retired. `state` is the record of
  /// the START that preceded them, or `NULL` to skip that check. `out_values`
  /// receives the layout's `value_count` differences and `out_flags` the
  /// observations about the interval. The function cannot tell whether a sample
  /// was written; the caller tracks completion. Inputs need DWORD alignment.
  /// Thread-safe; enters no driver.
  amdf_status_t(AMDF_CALL* counter_layout_decode)(
      const amdf_gpu_counter_layout_t* layout, const void* state,
      const void* begin_sample, const void* end_sample, uint32_t value_capacity,
      uint64_t* out_values, amdf_gpu_counter_decode_flags_t* out_flags);

  /// Requests the device's standard stable clocks for profiling.
  ///
  /// Counter clocks of some blocks are gated under the automatic power policy,
  /// and shader clocks vary with load. This request pins the driver's standard
  /// profiling state until the lease is destroyed. The setting is device-wide:
  /// it changes the speed of every process on the device. The driver admits one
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
} amdf_gpu_profiling_api_t;

#endif  // AMDF_GPU_PROFILING_H_
