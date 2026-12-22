// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/profile.h"

#include <inttypes.h>

#include "iree/base/threading/mutex.h"
#include "iree/hal/utils/profile_event_ring.h"

// Host metadata has no native resource or executable ownership. Its lifetime
// can extend to an explicit profile flush after the original code is unloaded.
struct iree_hal_amd_gpu_profile_executable_t {
  // Independent refcounted host metadata resource.
  iree_hal_resource_t resource;
  // Allocator for this object and its trailing load and function records.
  iree_allocator_t host_allocator;
  // Stable identity and complete executable summary.
  iree_hal_profile_executable_record_t record;
  // Packed function records and names, owned by this allocation.
  iree_const_byte_span_t functions;
  // Dense function-name views into functions, indexed by function ordinal.
  iree_string_view_t* function_names;
  // Retained original host artifact, without executable or native ownership.
  iree_byte_sequence_t* source;
  // Shared image identity followed by the original artifact bytes at emission.
  iree_hal_profile_executable_code_object_record_t code_object;
  // Contiguous original bytes, kept alive by source without a payload copy.
  iree_const_byte_span_t image;
  // Protects placement publication and bounded flush copies, never callouts.
  iree_slim_mutex_t loads_mutex;
  // Packed retained placement history, extended only on queue acquisition.
  iree_byte_span_t loads;
  // Initial inline records; a grown loads array owns its separate allocation.
  uint8_t* initial_loads;
  // Capacity of loads in records, including unused trailing storage.
  iree_host_size_t load_capacity;
  // Records already emitted in emitted_session; reset when a new session emits.
  iree_host_size_t emitted_load_count;
  // Last emitted device-local session, accessed only by serialized flush/end.
  iree_hal_profile_session_id_t emitted_session;
};

iree_status_t iree_hal_amd_gpu_profile_executable_add_load(
    iree_hal_amd_gpu_profile_executable_t* metadata, uint64_t virtual_base,
    uint64_t byte_length, uint64_t address) {
  if (!metadata) {
    return iree_ok_status();
  }
  const iree_host_size_t record_size =
      sizeof(iree_hal_profile_executable_code_object_load_record_t);
  // The executable serializes placement additions. Published records are
  // immutable, so allocation and copying need no exclusion from flush readers.
  const iree_host_size_t count = metadata->loads.data_length / record_size;
  iree_status_t status = iree_ok_status();
  uint8_t* records = NULL;
  iree_host_size_t capacity = metadata->load_capacity;
  uint8_t* retired_records = NULL;
  if (count == metadata->load_capacity) {
    if (!iree_host_size_checked_mul_add(4, count, 2, &capacity)) {
      status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                "GPU profile placement history overflows");
    }
    if (iree_status_is_ok(status)) {
      status = iree_allocator_malloc_array(metadata->host_allocator, capacity,
                                           record_size, (void**)&records);
    }
    if (iree_status_is_ok(status)) {
      memcpy(records, metadata->loads.data, metadata->loads.data_length);
    }
  }
  if (iree_status_is_ok(status)) {
    iree_hal_profile_executable_code_object_load_record_t load =
        iree_hal_profile_executable_code_object_load_record_default();
    load.physical_device_ordinal = 0;
    load.executable_id = metadata->record.executable_id;
    load.code_object_id = metadata->code_object.code_object_id;
    load.load_delta = (int64_t)(address - virtual_base);
    load.load_size = byte_length;
    iree_slim_mutex_lock(&metadata->loads_mutex);
    if (records) {
      retired_records = metadata->loads.data;
      metadata->loads.data = records;
      metadata->load_capacity = capacity;
    }
    memcpy(metadata->loads.data + metadata->loads.data_length, &load,
           sizeof(load));
    metadata->loads.data_length += record_size;
    iree_slim_mutex_unlock(&metadata->loads_mutex);
  }
  if (retired_records && retired_records != metadata->initial_loads) {
    iree_allocator_free(metadata->host_allocator, retired_records);
  }
  return status;
}

// Recorded facts of one dispatch.
typedef struct iree_hal_amd_gpu_profile_command_t {
  // Attribution completed by each execution.
  iree_hal_amd_gpu_profile_dispatch_t dispatch;
  // Placement of the dispatch's counter result in each execution.
  iree_hal_amd_gpu_profile_interval_t interval;
} iree_hal_amd_gpu_profile_command_t;

struct iree_hal_amd_gpu_profile_commands_t {
  // Independent host metadata resource, without resident IB ownership.
  iree_hal_resource_t resource;
  // Allocator for the object and recording-time dispatch array.
  iree_allocator_t host_allocator;
  // Public recording identity, independent of native program placements.
  iree_hal_profile_command_buffer_record_t record;
  // Dense dispatch templates; each owns its executable metadata reference.
  iree_hal_amd_gpu_profile_command_t* dispatches;
  // Initialized dispatch templates.
  uint32_t count;
  // Allocated recording-time array capacity.
  uint32_t capacity;
  // Dispatches with a counter interval, each writing one sample.
  uint32_t interval_count;
  // Counter results of one execution.
  struct {
    // Bytes of all heads and samples.
    uint64_t length;
    // Bytes of each head.
    uint32_t head_length;
    // Initialized head offsets.
    uint32_t head_count;
    // Offsets of all heads, in a recording-time array.
    uint64_t* head_offsets;
    // Allocated array capacity.
    iree_host_size_t head_capacity;
  } results;
  // Last emitted device-local session, accessed only by serialized flush/end.
  iree_hal_profile_session_id_t emitted_session;
};

static iree_atomic_int64_t iree_hal_amd_gpu_profile_next_executable_id =
    IREE_ATOMIC_VAR_INIT(1);

static void iree_hal_amd_gpu_profile_executable_destroy(
    iree_hal_resource_t* resource) {
  iree_hal_amd_gpu_profile_executable_t* metadata = (void*)resource;
  if (metadata->loads.data != metadata->initial_loads) {
    iree_allocator_free(metadata->host_allocator, metadata->loads.data);
  }
  iree_slim_mutex_deinitialize(&metadata->loads_mutex);
  iree_byte_sequence_release(metadata->source);
  iree_allocator_free(metadata->host_allocator, metadata);
}

iree_status_t iree_hal_amd_gpu_profile_executable_create(
    iree_hal_executable_t* executable, const iree_hal_amd_gpu_image_t* image,
    uint32_t load_count, const uint64_t* load_addresses,
    iree_allocator_t host_allocator,
    iree_hal_amd_gpu_profile_executable_t** out_metadata) {
  *out_metadata = NULL;
  iree_const_byte_span_t image_bytes;
  const bool contiguous =
      iree_byte_sequence_try_get_contiguous_span(image->source, &image_bytes);
  IREE_ASSERT(contiguous, "native executable storage must be contiguous");
  if (image_bytes.data_length >
      UINT32_MAX - sizeof(iree_hal_profile_executable_code_object_record_t)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "GPU profile code-object record exceeds 4 GiB");
  }
  const iree_host_size_t function_count =
      iree_hal_executable_function_count(executable);
  iree_host_size_t function_bytes = 0;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < function_count && iree_status_is_ok(status);
       ++i) {
    iree_hal_executable_function_info_t info;
    status = iree_hal_executable_function_info(
        executable, iree_hal_executable_function_from_index((uint32_t)i),
        &info);
    if (iree_status_is_ok(status) &&
        (!iree_host_size_checked_add(
             function_bytes,
             sizeof(iree_hal_profile_executable_function_record_t),
             &function_bytes) ||
         !iree_host_size_checked_add(function_bytes, info.name.size,
                                     &function_bytes))) {
      status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                "GPU profile metadata size overflows");
    }
  }
  iree_host_size_t size = 0, loads_offset = 0, names_offset = 0;
  iree_host_size_t functions_offset = 0;
  if (iree_status_is_ok(status)) {
    status = IREE_STRUCT_LAYOUT(
        sizeof(iree_hal_amd_gpu_profile_executable_t), &size,
        IREE_STRUCT_FIELD(load_count,
                          iree_hal_profile_executable_code_object_load_record_t,
                          &loads_offset),
        IREE_STRUCT_FIELD(function_count, iree_string_view_t, &names_offset),
        IREE_STRUCT_FIELD(function_bytes, uint8_t, &functions_offset));
  }
  iree_hal_amd_gpu_profile_executable_t* metadata = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(host_allocator, size, (void**)&metadata);
  }
  if (iree_status_is_ok(status)) {
    static const iree_hal_resource_vtable_t vtable = {
        .destroy = iree_hal_amd_gpu_profile_executable_destroy,
    };
    iree_hal_resource_initialize(&vtable, &metadata->resource);
    metadata->host_allocator = host_allocator;
    iree_slim_mutex_initialize(&metadata->loads_mutex);
    metadata->record = iree_hal_profile_executable_record_default();
    metadata->record.executable_id = (uint64_t)iree_atomic_fetch_add(
        &iree_hal_amd_gpu_profile_next_executable_id, 1,
        iree_memory_order_relaxed);
    metadata->record.function_count = (uint32_t)function_count;
    metadata->source = image->source;
    iree_byte_sequence_retain(metadata->source);
    metadata->image = image_bytes;
    metadata->code_object =
        iree_hal_profile_executable_code_object_record_default();
    metadata->code_object.record_length += (uint32_t)image_bytes.data_length;
    metadata->code_object.executable_id = metadata->record.executable_id;
    metadata->code_object.code_object_id = metadata->record.executable_id;
    metadata->code_object.data_length = image_bytes.data_length;
    metadata->loads = iree_make_byte_span(
        (uint8_t*)metadata + loads_offset,
        load_count *
            sizeof(iree_hal_profile_executable_code_object_load_record_t));
    metadata->initial_loads = metadata->loads.data;
    metadata->load_capacity = load_count;
    uint8_t* cursor = (uint8_t*)metadata + loads_offset;
    for (uint32_t i = 0; i < load_count; ++i) {
      iree_hal_profile_executable_code_object_load_record_t load =
          iree_hal_profile_executable_code_object_load_record_default();
      load.physical_device_ordinal = 0;
      load.executable_id = metadata->record.executable_id;
      load.code_object_id = metadata->code_object.code_object_id;
      load.load_delta = (int64_t)(load_addresses[i] - image->virtual_base);
      load.load_size = image->byte_length;
      memcpy(cursor, &load, sizeof(load));
      cursor += sizeof(load);
    }
    cursor = (uint8_t*)metadata + functions_offset;
    metadata->functions = iree_make_const_byte_span(cursor, function_bytes);
    metadata->function_names = (void*)((uint8_t*)metadata + names_offset);
    for (iree_host_size_t i = 0;
         i < function_count && iree_status_is_ok(status); ++i) {
      iree_hal_executable_function_info_t info;
      status = iree_hal_executable_function_info(
          executable, iree_hal_executable_function_from_index((uint32_t)i),
          &info);
      if (!iree_status_is_ok(status)) {
        continue;
      }
      iree_hal_profile_executable_function_record_t record =
          iree_hal_profile_executable_function_record_default();
      record.record_length = (uint32_t)(sizeof(record) + info.name.size);
      record.executable_id = metadata->record.executable_id;
      record.function_ordinal = (uint32_t)i;
      record.constant_byte_length = info.constant_byte_length;
      record.binding_count = info.binding_count;
      record.parameter_count = info.parameter_count;
      memcpy(record.workgroup_size, info.workgroup_size,
             sizeof(record.workgroup_size));
      record.name_length = (uint32_t)info.name.size;
      memcpy(cursor, &record, sizeof(record));
      if (info.name.size) {
        memcpy(cursor + sizeof(record), info.name.data, info.name.size);
      }
      metadata->function_names[i] = iree_make_string_view(
          (const char*)cursor + sizeof(record), info.name.size);
      cursor += record.record_length;
    }
  }
  if (iree_status_is_ok(status)) {
    *out_metadata = metadata;
  } else {
    iree_hal_amd_gpu_profile_executable_release(metadata);
  }
  return status;
}

void iree_hal_amd_gpu_profile_executable_retain(
    iree_hal_amd_gpu_profile_executable_t* metadata) {
  iree_hal_resource_retain(metadata);
}
void iree_hal_amd_gpu_profile_executable_release(
    iree_hal_amd_gpu_profile_executable_t* metadata) {
  iree_hal_resource_release(metadata);
}
uint64_t iree_hal_amd_gpu_profile_executable_id(
    const iree_hal_amd_gpu_profile_executable_t* metadata) {
  return metadata->record.executable_id;
}

static void iree_hal_amd_gpu_profile_commands_destroy(
    iree_hal_resource_t* resource) {
  iree_hal_amd_gpu_profile_commands_t* commands = (void*)resource;
  for (uint32_t i = 0; i < commands->count; ++i) {
    iree_hal_amd_gpu_profile_executable_release(
        commands->dispatches[i].dispatch.executable);
  }
  iree_allocator_free(commands->host_allocator, commands->results.head_offsets);
  iree_allocator_free(commands->host_allocator, commands->dispatches);
  iree_allocator_free(commands->host_allocator, commands);
}

iree_status_t iree_hal_amd_gpu_profile_commands_create(
    const iree_hal_profile_command_buffer_record_t* record,
    iree_allocator_t host_allocator,
    iree_hal_amd_gpu_profile_commands_t** out_commands) {
  *out_commands = NULL;
  iree_hal_amd_gpu_profile_commands_t* commands = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(host_allocator, sizeof(*commands),
                                             (void**)&commands));
  static const iree_hal_resource_vtable_t vtable = {
      .destroy = iree_hal_amd_gpu_profile_commands_destroy,
  };
  iree_hal_resource_initialize(&vtable, &commands->resource);
  commands->host_allocator = host_allocator;
  commands->record = *record;
  *out_commands = commands;
  return iree_ok_status();
}
void iree_hal_amd_gpu_profile_commands_retain(
    iree_hal_amd_gpu_profile_commands_t* commands) {
  iree_hal_resource_retain(commands);
}
void iree_hal_amd_gpu_profile_commands_release(
    iree_hal_amd_gpu_profile_commands_t* commands) {
  iree_hal_resource_release(commands);
}
iree_status_t iree_hal_amd_gpu_profile_commands_append(
    iree_hal_amd_gpu_profile_commands_t* commands,
    iree_hal_amd_gpu_profile_dispatch_t dispatch,
    iree_hal_amd_gpu_profile_interval_t interval) {
  if (commands->count == commands->capacity) {
    const uint64_t capacity =
        commands->capacity ? (uint64_t)commands->capacity * 2 : 16;
    if (capacity > UINT32_MAX / sizeof(commands->dispatches[0])) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "GPU profile command metadata exceeds 4 GiB");
    }
    IREE_RETURN_IF_ERROR(iree_allocator_realloc(
        commands->host_allocator,
        (iree_host_size_t)capacity * sizeof(commands->dispatches[0]),
        (void**)&commands->dispatches));
    commands->capacity = (uint32_t)capacity;
  }
  iree_hal_amd_gpu_profile_executable_retain(dispatch.executable);
  commands->dispatches[commands->count++] =
      (iree_hal_amd_gpu_profile_command_t){dispatch, interval};
  commands->interval_count += interval.omission == 0;
  return iree_ok_status();
}

uint32_t iree_hal_amd_gpu_profile_commands_count(
    const iree_hal_amd_gpu_profile_commands_t* commands) {
  return commands ? commands->count : 0;
}

iree_status_t iree_hal_amd_gpu_profile_commands_reserve_head(
    iree_hal_amd_gpu_profile_commands_t* commands, uint32_t length,
    uint64_t* out_offset) {
  IREE_ASSERT(!commands->results.head_count ||
              commands->results.head_length == length);
  if (commands->results.head_count == commands->results.head_capacity) {
    IREE_RETURN_IF_ERROR(iree_allocator_grow_array(
        commands->host_allocator, /*minimum_capacity=*/4,
        sizeof(commands->results.head_offsets[0]),
        &commands->results.head_capacity,
        (void**)&commands->results.head_offsets));
  }
  *out_offset = commands->results.length;
  commands->results.head_offsets[commands->results.head_count++] = *out_offset;
  commands->results.head_length = length;
  commands->results.length += length;
  return iree_ok_status();
}

uint64_t iree_hal_amd_gpu_profile_commands_reserve_sample(
    iree_hal_amd_gpu_profile_commands_t* commands, uint32_t length) {
  const uint64_t offset = commands->results.length;
  commands->results.length += length;
  return offset;
}

// Families that need attribution for every selected dispatch.
#define IREE_HAL_AMD_GPU_PROFILE_DISPATCH_FAMILIES      \
  (IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS |     \
   IREE_HAL_DEVICE_PROFILING_DATA_COUNTER_SAMPLES |     \
   IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_METADATA | \
   IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_TRACES)

// Families that need the time of every selected dispatch.
#define IREE_HAL_AMD_GPU_PROFILE_TIMESTAMP_FAMILIES \
  (IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS | \
   IREE_HAL_DEVICE_PROFILING_DATA_COUNTER_SAMPLES)

// Each queue retains this many public operations between explicit flushes.
#define IREE_HAL_AMD_GPU_PROFILE_CAPACITY 4096

typedef struct iree_hal_amd_gpu_profile_metadata_t {
  // Borrowed from commands, or directly retained for a direct dispatch.
  iree_hal_amd_gpu_profile_executable_t* executable;
  // Retained host recording metadata, absent for direct dispatches.
  iree_hal_amd_gpu_profile_commands_t* commands;
} iree_hal_amd_gpu_profile_metadata_t;

typedef struct iree_hal_amd_gpu_profile_stream_t {
  // Protects ring publication and flush commits, never a sink callback.
  iree_slim_mutex_t mutex;
  // Queue metadata accepted by the sink; accessed only by explicit flush/end.
  bool emitted;
  // Queue-local acceptance identity, independent of native chunk epochs.
  iree_atomic_int64_t next_submission_id;
  // Bounded records stored beside the owning stream allocation.
  iree_hal_profile_event_ring_t events;
  // Completed device events, never pointers to still-live native samples.
  iree_hal_profile_event_ring_t dispatches;
  // Host metadata ownership for each physical dispatch-ring slot.
  iree_hal_amd_gpu_profile_metadata_t* metadata;
} iree_hal_amd_gpu_profile_stream_t;

struct iree_hal_amd_gpu_profile_t {
  // Allocator owning this session, initial streams, and later stream additions.
  iree_allocator_t host_allocator;
  // Retained output sink; only explicit lifecycle calls may invoke it.
  iree_hal_profile_sink_t* sink;
  // Immutable session metadata shared by every chunk.
  iree_hal_profile_chunk_metadata_t metadata;
  // Highest installed queue coordinate plus one; protected by streams_mutex.
  uint32_t queue_count;
  // Initial streams share the session allocation; later streams own theirs.
  uint32_t initial_queue_count;
  // Protects directory publication and snapshots, never allocation or output.
  iree_slim_mutex_t streams_mutex;
  // Last emitted device metadata; accessed only by explicit flush/end.
  iree_hal_profile_device_record_t device;
  // Admitted immutable families; controls capture and stream emission.
  iree_hal_device_profiling_data_families_t families;
  // Immutable predicates; the optional pattern lives in trailing storage.
  iree_hal_profile_capture_filter_t filter;
  // Retained counter sampling, or NULL when the session has none.
  iree_hal_counter_profile_t* counters;
  // Execution traces; empty when the session has none.
  iree_hal_amd_gpu_profile_traces_t traces;
  // Retained metadata of the recording in the delivered trace, or NULL for a
  // direct dispatch. Belongs to the holder of the trace's result range.
  iree_hal_amd_gpu_profile_commands_t* traced_commands;
  // Stable directory for the device's bounded native coordinates. Only actual
  // participants allocate rings; ordinary devices allocate no profiling state.
  iree_hal_amd_gpu_profile_stream_t* streams[256];
};

static void iree_hal_amd_gpu_profile_metadata_release(
    iree_hal_amd_gpu_profile_metadata_t metadata) {
  if (metadata.commands) {
    iree_hal_amd_gpu_profile_commands_release(metadata.commands);
  } else {
    iree_hal_amd_gpu_profile_executable_release(metadata.executable);
  }
}

static void iree_hal_amd_gpu_profile_free(iree_hal_amd_gpu_profile_t* profile) {
  for (uint32_t i = 0; i < profile->queue_count; ++i) {
    iree_hal_amd_gpu_profile_stream_t* stream = profile->streams[i];
    if (!stream) {
      continue;
    }
    for (uint64_t j = stream->dispatches.read_position;
         j != stream->dispatches.write_position; ++j) {
      iree_hal_amd_gpu_profile_metadata_release(
          stream->metadata[j & stream->dispatches.mask]);
    }
    iree_slim_mutex_deinitialize(&stream->mutex);
    if (i >= profile->initial_queue_count) {
      iree_allocator_free(profile->host_allocator, stream);
    }
  }
  iree_slim_mutex_deinitialize(&profile->streams_mutex);
  iree_hal_amd_gpu_profile_commands_release(profile->traced_commands);
  if (profile->counters) {
    // Recordings can still retain the sampling object, but not the clocks.
    iree_hal_counter_profile_end(profile->counters);
    iree_hal_counter_profile_release(profile->counters);
  }
  iree_hal_profile_sink_release(profile->sink);
  iree_allocator_free(profile->host_allocator, profile);
}

static iree_status_t iree_hal_amd_gpu_profile_write(
    iree_hal_amd_gpu_profile_t* profile, iree_string_view_t content_type,
    uint32_t queue_ordinal, iree_const_byte_span_t bytes) {
  iree_hal_profile_chunk_metadata_t metadata = profile->metadata;
  metadata.content_type = content_type;
  metadata.queue_ordinal = queue_ordinal;
  metadata.stream_id = queue_ordinal == UINT32_MAX ? 0 : queue_ordinal + 1ull;
  return iree_hal_profile_sink_write(profile->sink, &metadata, 1, &bytes);
}

static iree_status_t iree_hal_amd_gpu_profile_write_executable_metadata(
    iree_hal_amd_gpu_profile_t* profile,
    iree_hal_amd_gpu_profile_executable_t* executable) {
  if (executable->emitted_session == profile->metadata.session_id) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_profile_write(
      profile, IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLES, UINT32_MAX,
      iree_make_const_byte_span(&executable->record,
                                sizeof(executable->record))));
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_profile_write(
      profile, IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLE_FUNCTIONS, UINT32_MAX,
      executable->functions));
  iree_hal_profile_chunk_metadata_t metadata = profile->metadata;
  metadata.content_type = IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLE_CODE_OBJECTS;
  const iree_const_byte_span_t image_spans[] = {
      iree_make_const_byte_span(&executable->code_object,
                                sizeof(executable->code_object)),
      executable->image,
  };
  IREE_RETURN_IF_ERROR(iree_hal_profile_sink_write(
      profile->sink, &metadata, IREE_ARRAYSIZE(image_spans), image_spans));
  executable->emitted_session = profile->metadata.session_id;
  executable->emitted_load_count = 0;
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_gpu_profile_write_executable(
    iree_hal_amd_gpu_profile_t* profile,
    iree_hal_amd_gpu_profile_executable_t* executable) {
  IREE_RETURN_IF_ERROR(
      iree_hal_amd_gpu_profile_write_executable_metadata(profile, executable));
  iree_slim_mutex_lock(&executable->loads_mutex);
  const iree_host_size_t record_size =
      sizeof(iree_hal_profile_executable_code_object_load_record_t);
  // A finite prefix prevents concurrent placement from extending this flush.
  const iree_host_size_t count = executable->loads.data_length / record_size;
  iree_slim_mutex_unlock(&executable->loads_mutex);
  // Sink input must survive placement-history growth without owning another
  // allocation. Bound shared exclusion to a small copy, independent of history.
  iree_hal_profile_executable_code_object_load_record_t records[32];
  iree_status_t status = iree_ok_status();
  while (executable->emitted_load_count < count && iree_status_is_ok(status)) {
    const iree_host_size_t batch_count = iree_min(
        count - executable->emitted_load_count, IREE_ARRAYSIZE(records));
    iree_slim_mutex_lock(&executable->loads_mutex);
    memcpy(
        records,
        executable->loads.data + executable->emitted_load_count * record_size,
        batch_count * record_size);
    iree_slim_mutex_unlock(&executable->loads_mutex);
    status = iree_hal_amd_gpu_profile_write(
        profile, IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLE_CODE_OBJECT_LOADS,
        UINT32_MAX,
        iree_make_const_byte_span(records, batch_count * record_size));
    if (iree_status_is_ok(status)) {
      executable->emitted_load_count += batch_count;
    }
  }
  return status;
}

// Writes the command buffer behind a recording's dispatches once per session.
static iree_status_t iree_hal_amd_gpu_profile_write_command_buffer(
    iree_hal_amd_gpu_profile_t* profile,
    iree_hal_amd_gpu_profile_commands_t* commands) {
  if (commands->emitted_session == profile->metadata.session_id) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_profile_write(
      profile, IREE_HAL_PROFILE_CONTENT_TYPE_COMMAND_BUFFERS, UINT32_MAX,
      iree_make_const_byte_span(&commands->record, sizeof(commands->record))));
  commands->emitted_session = profile->metadata.session_id;
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_gpu_profile_flush_dispatches(
    iree_hal_amd_gpu_profile_t* profile, uint32_t ordinal,
    iree_hal_amd_gpu_profile_stream_t* stream) {
  iree_hal_profile_event_ring_snapshot_t snapshot;
  iree_slim_mutex_lock(&stream->mutex);
  iree_status_t status =
      iree_hal_profile_event_ring_snapshot(&stream->dispatches, &snapshot);
  iree_slim_mutex_unlock(&stream->mutex);
  if (!iree_status_is_ok(status) ||
      (!snapshot.record_count && !snapshot.dropped_record_count)) {
    return status;
  }
  for (uint64_t i = 0; i < snapshot.record_count && iree_status_is_ok(status);
       ++i) {
    const iree_hal_amd_gpu_profile_metadata_t* metadata =
        &stream
             ->metadata[(snapshot.read_position + i) & stream->dispatches.mask];
    status = iree_hal_amd_gpu_profile_write_executable(profile,
                                                       metadata->executable);
    if (iree_status_is_ok(status) && metadata->commands) {
      status = iree_hal_amd_gpu_profile_write_command_buffer(
          profile, metadata->commands);
    }
  }
  if (iree_status_is_ok(status) &&
      (profile->families & IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS)) {
    iree_hal_profile_chunk_metadata_t metadata = profile->metadata;
    metadata.content_type = IREE_HAL_PROFILE_CONTENT_TYPE_DISPATCH_EVENTS;
    metadata.queue_ordinal = ordinal;
    metadata.stream_id = ordinal + 1ull;
    metadata.dropped_record_count = snapshot.dropped_record_count;
    if (snapshot.dropped_record_count) {
      metadata.flags |= IREE_HAL_PROFILE_CHUNK_FLAG_TRUNCATED;
    }
    status = iree_hal_profile_sink_write(
        profile->sink, &metadata, snapshot.record_span_count,
        snapshot.record_span_count ? snapshot.record_spans : NULL);
  } else if (iree_status_is_ok(status) && snapshot.dropped_record_count) {
    // A lost dispatch may reference an executable already emitted elsewhere.
    // Metadata is incomplete, but the number of missing unique identities is
    // unknown; it is not the number of dropped dispatches.
    iree_hal_profile_chunk_metadata_t metadata = profile->metadata;
    metadata.content_type = IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLES;
    metadata.queue_ordinal = ordinal;
    metadata.stream_id = ordinal + 1ull;
    metadata.flags |= IREE_HAL_PROFILE_CHUNK_FLAG_TRUNCATED;
    status = iree_hal_profile_sink_write(profile->sink, &metadata, 0, NULL);
  }
  if (iree_status_is_ok(status)) {
    for (uint64_t i = 0; i < snapshot.record_count; ++i) {
      iree_hal_amd_gpu_profile_metadata_release(
          stream->metadata[(snapshot.read_position + i) &
                           stream->dispatches.mask]);
    }
    iree_slim_mutex_lock(&stream->mutex);
    iree_hal_profile_event_ring_commit_snapshot(&stream->dispatches, &snapshot);
    iree_slim_mutex_unlock(&stream->mutex);
  }
  return status;
}

// Writes the traces collected so far. |ready| was read before the dispatches
// were written, so a direct dispatch that a trace names is in the profile.
static iree_status_t iree_hal_amd_gpu_profile_flush_traces(
    iree_hal_amd_gpu_profile_t* profile, bool ready) {
  iree_hal_amd_gpu_profile_commands_t* commands =
      ready ? profile->traced_commands : NULL;
  if (commands) {
    // The trace holds instructions of every dispatch in the recording, also of
    // those that the filter kept out of the dispatch stream.
    for (uint32_t i = 0; i < commands->count; ++i) {
      IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_profile_write_executable(
          profile, commands->dispatches[i].dispatch.executable));
    }
    IREE_RETURN_IF_ERROR(
        iree_hal_amd_gpu_profile_write_command_buffer(profile, commands));
  }
  IREE_RETURN_IF_ERROR(iree_hal_trace_profile_flush(
      profile->traces.profile, profile->sink, &profile->metadata, ready));
  if (ready) {
    profile->traced_commands = NULL;
    iree_hal_amd_gpu_profile_commands_release(commands);
    iree_hal_trace_profile_recycle(profile->traces.profile);
  }
  return iree_ok_status();
}

static void iree_hal_amd_gpu_profile_stream_initialize(
    iree_hal_amd_gpu_profile_stream_t* stream,
    iree_hal_profile_queue_event_t* records,
    iree_hal_profile_dispatch_event_t* dispatches,
    iree_hal_amd_gpu_profile_metadata_t* metadata) {
  iree_slim_mutex_initialize(&stream->mutex);
  stream->emitted = false;
  iree_atomic_store(&stream->next_submission_id, 1, iree_memory_order_relaxed);
  iree_hal_profile_event_ring_initialize(records, sizeof(*records),
                                         IREE_HAL_AMD_GPU_PROFILE_CAPACITY,
                                         &stream->events);
  iree_hal_profile_event_ring_initialize(
      dispatches, sizeof(*dispatches),
      dispatches ? IREE_HAL_AMD_GPU_PROFILE_CAPACITY : 0, &stream->dispatches);
  stream->metadata = metadata;
}

iree_status_t iree_hal_amd_gpu_profile_register_queue(
    iree_hal_amd_gpu_profile_t* profile, uint32_t queue_ordinal) {
  if (!profile) {
    return iree_ok_status();
  }
  // Membership serializes registration of each coordinate. Flush only reads
  // the directory, and installed streams live until the session ends.
  if (profile->streams[queue_ordinal]) {
    return iree_ok_status();
  }
  const uint32_t dispatch_count =
      iree_hal_amd_gpu_profile_captures_dispatches(profile)
          ? IREE_HAL_AMD_GPU_PROFILE_CAPACITY
          : 0;
  iree_host_size_t size = 0, records_offset = 0, dispatches_offset = 0;
  iree_host_size_t metadata_offset = 0;
  iree_status_t status = IREE_STRUCT_LAYOUT(
      sizeof(iree_hal_amd_gpu_profile_stream_t), &size,
      IREE_STRUCT_FIELD(IREE_HAL_AMD_GPU_PROFILE_CAPACITY,
                        iree_hal_profile_queue_event_t, &records_offset),
      IREE_STRUCT_FIELD(dispatch_count, iree_hal_profile_dispatch_event_t,
                        &dispatches_offset),
      IREE_STRUCT_FIELD(dispatch_count, iree_hal_amd_gpu_profile_metadata_t,
                        &metadata_offset));
  iree_hal_amd_gpu_profile_stream_t* stream = NULL;
  if (iree_status_is_ok(status)) {
    status =
        iree_allocator_malloc(profile->host_allocator, size, (void**)&stream);
  }
  if (iree_status_is_ok(status)) {
    iree_hal_amd_gpu_profile_stream_initialize(
        stream, (void*)((uint8_t*)stream + records_offset),
        dispatch_count ? (void*)((uint8_t*)stream + dispatches_offset) : NULL,
        dispatch_count ? (void*)((uint8_t*)stream + metadata_offset) : NULL);
    iree_slim_mutex_lock(&profile->streams_mutex);
    profile->streams[queue_ordinal] = stream;
    profile->queue_count = iree_max(profile->queue_count, queue_ordinal + 1);
    iree_slim_mutex_unlock(&profile->streams_mutex);
  }
  return status;
}

iree_status_t iree_hal_amd_gpu_profile_begin(
    const iree_hal_device_profiling_options_t* options,
    iree_hal_profile_session_id_t session_id, uint32_t queue_count,
    uint64_t timestamp_frequency_hz, iree_hal_counter_profile_t* counters,
    const iree_hal_amd_gpu_profile_traces_t* traces,
    iree_allocator_t host_allocator, iree_hal_amd_gpu_profile_t** out_profile) {
  *out_profile = NULL;
  iree_hal_device_profiling_data_families_t families = options->data_families;
  if (!families &&
      iree_hal_device_profiling_options_requests_lightweight_statistics(
          options)) {
    families = IREE_HAL_DEVICE_PROFILING_DATA_QUEUE_EVENTS;
  }
  if (!families) {
    return iree_ok_status();
  }
  const uint64_t supported =
      IREE_HAL_DEVICE_PROFILING_DATA_QUEUE_EVENTS |
      IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS |
      IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_METADATA |
      (counters ? IREE_HAL_DEVICE_PROFILING_DATA_COUNTER_SAMPLES : 0) |
      (traces ? IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_TRACES : 0);
  if (families & ~supported) {
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "unsupported GPU profiling data families 0x%" PRIx64,
        families & ~supported);
  }
  if (options->counter_set_count && !counters) {
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "GPU queue profiling reads counters only as counter samples");
  }
  if ((families & IREE_HAL_AMD_GPU_PROFILE_TIMESTAMP_FAMILIES) &&
      !timestamp_frequency_hz) {
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "GPU dispatch profiling requires a native queue clock");
  }
  iree_host_size_t record_count = 0;
  if (!iree_host_size_checked_mul(
          queue_count, IREE_HAL_AMD_GPU_PROFILE_CAPACITY, &record_count)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "GPU profiling stream capacity overflows");
  }
  const iree_host_size_t dispatch_count =
      (families & IREE_HAL_AMD_GPU_PROFILE_DISPATCH_FAMILIES) ? record_count
                                                              : 0;
  iree_host_size_t size = 0, streams_offset = 0, records_offset = 0;
  iree_host_size_t dispatches_offset = 0, metadata_offset = 0,
                   pattern_offset = 0;
  const iree_string_view_t pattern =
      iree_any_bit_set(
          options->capture_filter.flags,
          IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_EXECUTABLE_FUNCTION_PATTERN)
          ? options->capture_filter.executable_function_pattern
          : iree_string_view_empty();
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      sizeof(iree_hal_amd_gpu_profile_t), &size,
      IREE_STRUCT_FIELD(queue_count, iree_hal_amd_gpu_profile_stream_t,
                        &streams_offset),
      IREE_STRUCT_FIELD(record_count, iree_hal_profile_queue_event_t,
                        &records_offset),
      IREE_STRUCT_FIELD(dispatch_count, iree_hal_profile_dispatch_event_t,
                        &dispatches_offset),
      IREE_STRUCT_FIELD(dispatch_count, iree_hal_amd_gpu_profile_metadata_t,
                        &metadata_offset),
      IREE_STRUCT_FIELD(pattern.size, char, &pattern_offset)));
  iree_hal_amd_gpu_profile_t* profile = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, size, (void**)&profile));
  profile->host_allocator = host_allocator;
  profile->sink = options->sink;
  iree_hal_profile_sink_retain(profile->sink);
  profile->queue_count = queue_count;
  profile->initial_queue_count = queue_count;
  iree_slim_mutex_initialize(&profile->streams_mutex);
  profile->families = families;
  if (families & IREE_HAL_DEVICE_PROFILING_DATA_COUNTER_SAMPLES) {
    profile->counters = counters;
    iree_hal_counter_profile_retain(counters);
  }
  if (families & IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_TRACES) {
    profile->traces = *traces;
  }
  profile->filter = options->capture_filter;
  profile->filter.executable_function_pattern = iree_string_view_empty();
  if (pattern.size) {
    char* target = (char*)profile + pattern_offset;
    memcpy(target, pattern.data, pattern.size);
    profile->filter.executable_function_pattern =
        iree_make_string_view(target, pattern.size);
  }
  iree_hal_amd_gpu_profile_stream_t* streams =
      (void*)((uint8_t*)profile + streams_offset);
  profile->metadata = iree_hal_profile_chunk_metadata_default();
  profile->metadata.name = IREE_SV("amd-gpu");
  profile->metadata.content_type = IREE_HAL_PROFILE_CONTENT_TYPE_SESSION;
  profile->metadata.session_id = session_id;
  profile->metadata.physical_device_ordinal = 0;
  iree_hal_profile_queue_event_t* records =
      (void*)((uint8_t*)profile + records_offset);
  for (uint32_t i = 0; i < queue_count; ++i) {
    profile->streams[i] = &streams[i];
    iree_hal_profile_dispatch_event_t* dispatch_records =
        (void*)((uint8_t*)profile + dispatches_offset);
    iree_hal_amd_gpu_profile_metadata_t* metadata =
        (void*)((uint8_t*)profile + metadata_offset);
    const iree_host_size_t offset =
        (iree_host_size_t)i * IREE_HAL_AMD_GPU_PROFILE_CAPACITY;
    iree_hal_amd_gpu_profile_stream_initialize(
        &streams[i], records + offset,
        dispatch_count ? dispatch_records + offset : NULL,
        dispatch_count ? metadata + offset : NULL);
  }
  iree_status_t status =
      iree_hal_profile_sink_begin_session(profile->sink, &profile->metadata);
  const bool begun = iree_status_is_ok(status);
  if (iree_status_is_ok(status)) {
    iree_hal_profile_device_record_t record =
        iree_hal_profile_device_record_default();
    record.physical_device_ordinal = 0;
    record.queue_count = queue_count;
    if (timestamp_frequency_hz) {
      record.flags |= IREE_HAL_PROFILE_DEVICE_FLAG_TIMESTAMP_FREQUENCY;
      record.timestamp_frequency_hz = timestamp_frequency_hz;
    }
    profile->device = record;
    status = iree_hal_amd_gpu_profile_write(
        profile, IREE_HAL_PROFILE_CONTENT_TYPE_DEVICES, UINT32_MAX,
        iree_make_const_byte_span(&record, sizeof(record)));
  }
  for (uint32_t i = 0; i < queue_count && iree_status_is_ok(status); ++i) {
    iree_hal_profile_queue_record_t record =
        iree_hal_profile_queue_record_default();
    record.physical_device_ordinal = 0;
    record.queue_ordinal = i;
    record.stream_id = i + 1ull;
    status = iree_hal_amd_gpu_profile_write(
        profile, IREE_HAL_PROFILE_CONTENT_TYPE_QUEUES, i,
        iree_make_const_byte_span(&record, sizeof(record)));
    profile->streams[i]->emitted = iree_status_is_ok(status);
  }
  if (iree_status_is_ok(status)) {
    *out_profile = profile;
  } else {
    if (begun) {
      const iree_status_code_t code = iree_status_code(status);
      status = iree_status_join(
          status, iree_hal_profile_sink_end_session(profile->sink,
                                                    &profile->metadata, code));
    }
    iree_hal_amd_gpu_profile_free(profile);
  }
  return status;
}

iree_status_t iree_hal_amd_gpu_profile_flush(
    iree_hal_amd_gpu_profile_t* profile) {
  if (!profile) {
    return iree_ok_status();
  }
  // Explicit lifecycle calls are externally serialized. Registration may run
  // during output, but every captured stream remains valid through session end.
  iree_hal_amd_gpu_profile_stream_t* streams[IREE_ARRAYSIZE(profile->streams)];
  iree_slim_mutex_lock(&profile->streams_mutex);
  const uint32_t queue_count = profile->queue_count;
  memcpy(streams, profile->streams, queue_count * sizeof(*streams));
  iree_slim_mutex_unlock(&profile->streams_mutex);

  // A counter sample follows its dispatch event into the stream. Samples kept
  // so far therefore refer only to dispatches written below.
  const uint64_t counter_position =
      profile->counters ? iree_hal_counter_profile_position(profile->counters)
                        : 0;
  const bool trace_ready =
      profile->traces.profile &&
      iree_hal_trace_profile_is_ready(profile->traces.profile);

  // Metadata precedes every referring event. Commit successful queue records
  // separately so a failed device record can retry without repeating them.
  iree_status_t status = iree_ok_status();
  uint32_t stream_count = 0;
  for (uint32_t i = 0; i < queue_count && iree_status_is_ok(status); ++i) {
    if (!streams[i]) {
      continue;
    }
    ++stream_count;
    if (streams[i]->emitted) {
      continue;
    }
    iree_hal_profile_queue_record_t record =
        iree_hal_profile_queue_record_default();
    record.physical_device_ordinal = 0;
    record.queue_ordinal = i;
    record.stream_id = i + 1ull;
    status = iree_hal_amd_gpu_profile_write(
        profile, IREE_HAL_PROFILE_CONTENT_TYPE_QUEUES, i,
        iree_make_const_byte_span(&record, sizeof(record)));
    streams[i]->emitted = iree_status_is_ok(status);
  }
  if (iree_status_is_ok(status) &&
      stream_count != profile->device.queue_count) {
    iree_hal_profile_device_record_t device = profile->device;
    device.queue_count = stream_count;
    status = iree_hal_amd_gpu_profile_write(
        profile, IREE_HAL_PROFILE_CONTENT_TYPE_DEVICES, UINT32_MAX,
        iree_make_const_byte_span(&device, sizeof(device)));
    if (iree_status_is_ok(status)) {
      profile->device = device;
    }
  }
  for (uint32_t i = 0; i < queue_count && iree_status_is_ok(status); ++i) {
    iree_hal_amd_gpu_profile_stream_t* stream = streams[i];
    if (!stream) {
      continue;
    }
    status = iree_hal_amd_gpu_profile_flush_dispatches(profile, i, stream);
    if (!iree_status_is_ok(status)) {
      continue;
    }
    iree_hal_profile_event_ring_snapshot_t snapshot;
    iree_slim_mutex_lock(&stream->mutex);
    status = iree_hal_profile_event_ring_snapshot(&stream->events, &snapshot);
    iree_slim_mutex_unlock(&stream->mutex);
    if (!iree_status_is_ok(status) ||
        (!snapshot.record_count && !snapshot.dropped_record_count)) {
      continue;
    }
    iree_hal_profile_chunk_metadata_t metadata = profile->metadata;
    metadata.content_type = IREE_HAL_PROFILE_CONTENT_TYPE_QUEUE_EVENTS;
    metadata.queue_ordinal = i;
    metadata.stream_id = i + 1ull;
    metadata.dropped_record_count = snapshot.dropped_record_count;
    if (snapshot.dropped_record_count) {
      metadata.flags |= IREE_HAL_PROFILE_CHUNK_FLAG_TRUNCATED;
    }
    status = iree_hal_profile_sink_write(
        profile->sink, &metadata, snapshot.record_span_count,
        snapshot.record_span_count ? snapshot.record_spans : NULL);
    if (iree_status_is_ok(status)) {
      iree_slim_mutex_lock(&stream->mutex);
      iree_hal_profile_event_ring_commit_snapshot(&stream->events, &snapshot);
      iree_slim_mutex_unlock(&stream->mutex);
    }
  }
  if (iree_status_is_ok(status) && profile->counters) {
    status = iree_hal_counter_profile_flush(
        profile->counters, profile->sink, &profile->metadata, counter_position);
  }
  if (iree_status_is_ok(status) && profile->traces.profile) {
    status = iree_hal_amd_gpu_profile_flush_traces(profile, trace_ready);
  }
  return status;
}

iree_status_t iree_hal_amd_gpu_profile_end(
    iree_hal_amd_gpu_profile_t* profile) {
  if (!profile) {
    return iree_ok_status();
  }
  iree_status_t status = iree_hal_amd_gpu_profile_flush(profile);
  const iree_status_code_t code = iree_status_code(status);
  status =
      iree_status_join(status, iree_hal_profile_sink_end_session(
                                   profile->sink, &profile->metadata, code));
  iree_hal_amd_gpu_profile_free(profile);
  return status;
}

void iree_hal_amd_gpu_profile_operation_initialize(
    iree_hal_amd_gpu_profile_t* profile, uint32_t queue_ordinal,
    iree_hal_profile_queue_event_type_t type, iree_host_size_t wait_count,
    iree_host_size_t signal_count, iree_host_size_t operation_count,
    iree_hal_amd_gpu_profile_operation_t* operation) {
  *operation = (iree_hal_amd_gpu_profile_operation_t){
      .event = iree_hal_profile_queue_event_default()};
  iree_hal_profile_queue_event_t* event = &operation->event;
  event->type = type;
  event->host_time_ns = iree_time_now();
  event->submission_id = iree_atomic_fetch_add(
      &profile->streams[queue_ordinal]->next_submission_id, 1,
      iree_memory_order_relaxed);
  event->physical_device_ordinal = 0;
  event->queue_ordinal = queue_ordinal;
  event->stream_id = queue_ordinal + 1ull;
  event->wait_count = (uint32_t)iree_min(wait_count, UINT32_MAX);
  event->signal_count = (uint32_t)iree_min(signal_count, UINT32_MAX);
  event->operation_count = (uint32_t)iree_min(operation_count, UINT32_MAX);
  event->dependency_strategy =
      wait_count ? IREE_HAL_PROFILE_QUEUE_DEPENDENCY_STRATEGY_INLINE
                 : IREE_HAL_PROFILE_QUEUE_DEPENDENCY_STRATEGY_NONE;
}

void iree_hal_amd_gpu_profile_operation_record(
    iree_hal_amd_gpu_profile_t* profile,
    iree_hal_amd_gpu_profile_operation_t* operation, bool ready,
    uint32_t native_wait_count) {
  if (!operation || operation->recorded) {
    return;
  }
  operation->recorded = true;
  if (!ready) {
    iree_hal_amd_gpu_profile_operation_cancel(profile, operation);
  }
  iree_hal_profile_queue_event_t* event = &operation->event;
  event->ready_host_time_ns = ready ? iree_time_now() : 0;
  event->barrier_count = native_wait_count;
  if (native_wait_count &&
      !iree_any_bit_set(event->flags,
                        IREE_HAL_PROFILE_QUEUE_EVENT_FLAG_SOFTWARE_DEFERRED)) {
    event->dependency_strategy =
        IREE_HAL_PROFILE_QUEUE_DEPENDENCY_STRATEGY_DEVICE_BARRIER;
  }
  if (!(profile->families & IREE_HAL_DEVICE_PROFILING_DATA_QUEUE_EVENTS)) {
    return;
  }
  iree_hal_amd_gpu_profile_stream_t* stream =
      profile->streams[event->queue_ordinal];
  uint64_t position = 0, event_id = 0;
  iree_slim_mutex_lock(&stream->mutex);
  if (iree_hal_profile_event_ring_try_append(&stream->events, &position,
                                             &event_id)) {
    event->event_id = event_id;
    *(iree_hal_profile_queue_event_t*)iree_hal_profile_event_ring_record_at(
        &stream->events, position) = *event;
  }
  iree_slim_mutex_unlock(&stream->mutex);
}

bool iree_hal_amd_gpu_profile_captures_dispatches(
    const iree_hal_amd_gpu_profile_t* profile) {
  return profile &&
         (profile->families & IREE_HAL_AMD_GPU_PROFILE_DISPATCH_FAMILIES);
}

bool iree_hal_amd_gpu_profile_timestamps_dispatches(
    const iree_hal_amd_gpu_profile_t* profile) {
  return profile &&
         (profile->families & IREE_HAL_AMD_GPU_PROFILE_TIMESTAMP_FAMILIES);
}

iree_hal_counter_profile_t* iree_hal_amd_gpu_profile_counters(
    const iree_hal_amd_gpu_profile_t* profile) {
  return profile ? profile->counters : NULL;
}

const iree_hal_amd_gpu_profile_traces_t* iree_hal_amd_gpu_profile_traces(
    const iree_hal_amd_gpu_profile_t* profile) {
  return profile && profile->traces.profile ? &profile->traces : NULL;
}

bool iree_hal_amd_gpu_profile_captures_commands(
    const iree_hal_amd_gpu_profile_t* profile, uint32_t queue_ordinal,
    uint64_t command_buffer_id) {
  if (!iree_hal_amd_gpu_profile_captures_dispatches(profile)) {
    return false;
  }
  const iree_hal_profile_capture_filter_t* filter = &profile->filter;
  return (!(filter->flags &
            IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_COMMAND_BUFFER_ID) ||
          filter->command_buffer_id == command_buffer_id) &&
         (!(filter->flags &
            IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_PHYSICAL_DEVICE_ORDINAL) ||
          filter->physical_device_ordinal == 0) &&
         (!(filter->flags &
            IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_QUEUE_ORDINAL) ||
          filter->queue_ordinal == queue_ordinal);
}

bool iree_hal_amd_gpu_profile_captures_dispatch(
    const iree_hal_amd_gpu_profile_t* profile, uint32_t queue_ordinal,
    uint64_t command_buffer_id, uint32_t command_index,
    iree_string_view_t function_name) {
  if (!iree_hal_amd_gpu_profile_captures_dispatches(profile)) {
    return false;
  }
  const iree_hal_profile_capture_filter_t* filter = &profile->filter;
  return iree_hal_profile_capture_filter_matches_location(
             filter, command_buffer_id, command_index, 0, queue_ordinal) &&
         (!(filter->flags &
            IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_EXECUTABLE_FUNCTION_PATTERN) ||
          iree_string_view_match_pattern(function_name,
                                         filter->executable_function_pattern));
}

// Evaluates the filter for one recorded dispatch.
static bool iree_hal_amd_gpu_profile_captures_recorded(
    const iree_hal_amd_gpu_profile_t* profile, uint32_t queue_ordinal,
    const iree_hal_amd_gpu_profile_dispatch_t* dispatch) {
  if (!profile->filter.flags) {
    return true;
  }
  const iree_string_view_t name =
      (profile->filter.flags &
       IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_EXECUTABLE_FUNCTION_PATTERN)
          ? dispatch->executable
                ->function_names[dispatch->event.function_ordinal]
          : iree_string_view_empty();
  return iree_hal_amd_gpu_profile_captures_dispatch(
      profile, queue_ordinal, dispatch->event.command_buffer_id,
      dispatch->event.command_index, name);
}

bool iree_hal_amd_gpu_profile_claim_trace(
    iree_hal_amd_gpu_profile_t* profile,
    iree_hal_profile_collection_reasons_t conflict,
    iree_hal_amd_gpu_profile_operation_t* operation) {
  // The caller has already matched a direct dispatch.
  bool selected = operation->completion.count != 0;
  if (operation->commands) {
    selected = false;
    for (uint32_t i = 0; i < operation->commands->count && !selected; ++i) {
      selected = iree_hal_amd_gpu_profile_captures_recorded(
          profile, operation->event.queue_ordinal,
          &operation->commands->dispatches[i].dispatch);
    }
  }
  if (!selected) {
    return false;
  }
  if (conflict) {
    iree_hal_trace_profile_skip(profile->traces.profile, conflict);
    return false;
  }
  operation->traced = iree_hal_trace_profile_claim(profile->traces.profile);
  return operation->traced;
}

void iree_hal_amd_gpu_profile_operation_cancel(
    iree_hal_amd_gpu_profile_t* profile,
    iree_hal_amd_gpu_profile_operation_t* operation) {
  if (operation && operation->traced) {
    operation->traced = false;
    iree_hal_trace_profile_cancel(profile->traces.profile);
  }
}

static_assert(IREE_HAL_PROFILE_COLLECTION_REASON_BUSY <= UINT16_MAX,
              "operations keep collection reasons in 16 bits");

uint32_t iree_hal_amd_gpu_profile_capture_count(
    const iree_hal_amd_gpu_profile_operation_t* operation) {
  if (!operation->sampled_count) {
    return 0;
  }
  return operation->commands ? operation->commands->interval_count : 1;
}

const uint64_t* iree_hal_amd_gpu_profile_operation_heads(
    const iree_hal_amd_gpu_profile_operation_t* operation,
    uint32_t* out_count) {
  static const uint64_t direct_offset = 0;
  if (!operation->commands) {
    *out_count = 1;
    return &direct_offset;
  }
  *out_count = operation->commands->results.head_count;
  return operation->commands->results.head_offsets;
}

uint64_t iree_hal_amd_gpu_profile_storage_length(
    const iree_hal_amd_gpu_profile_operation_t* operation,
    uint32_t result_length) {
  if (!iree_hal_amd_gpu_profile_capture_count(operation)) {
    return (uint64_t)operation->completion.count *
           operation->completion.sample_stride;
  }
  return iree_hal_amd_gpu_profile_captures_offset(operation) +
         (operation->commands ? operation->commands->results.length
                              : result_length);
}

// Accounts for one selected dispatch in the session's counter samples. |event|
// is the dispatch's record, or NULL if the stream had no room for it.
static void iree_hal_amd_gpu_profile_complete_capture(
    iree_hal_amd_gpu_profile_t* profile,
    const iree_hal_amd_gpu_profile_operation_t* operation,
    iree_hal_amd_gpu_profile_interval_t interval,
    const iree_hal_profile_dispatch_event_t* event) {
  if (interval.omission || !operation->sampled_count) {
    iree_hal_counter_profile_skip(
        profile->counters,
        interval.omission ? interval.omission : operation->capture_omission, 1);
    return;
  }
  if (interval.index >= operation->sampled_count) {
    iree_hal_counter_profile_lose(profile->counters,
                                  IREE_HAL_PROFILE_COLLECTION_REASON_LIMIT, 1);
    return;
  }
  if (!event) {
    // Without the dispatch's metadata the sample could not be attributed.
    iree_hal_counter_profile_lose(
        profile->counters, IREE_HAL_PROFILE_COLLECTION_REASON_CAPACITY, 1);
    return;
  }
  iree_hal_profile_counter_sample_record_t sample =
      iree_hal_profile_counter_sample_record_default();
  sample.scope = IREE_HAL_PROFILE_COUNTER_SAMPLE_SCOPE_DISPATCH;
  sample.flags = IREE_HAL_PROFILE_COUNTER_SAMPLE_FLAG_DEVICE_TICK_RANGE;
  if (profile->families & IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS) {
    sample.flags |= IREE_HAL_PROFILE_COUNTER_SAMPLE_FLAG_DISPATCH_EVENT;
    sample.dispatch_event_id = event->event_id;
  }
  if (event->flags & IREE_HAL_PROFILE_DISPATCH_EVENT_FLAG_COMMAND_BUFFER) {
    sample.flags |= IREE_HAL_PROFILE_COUNTER_SAMPLE_FLAG_COMMAND_OPERATION;
    sample.command_buffer_id = event->command_buffer_id;
    sample.command_index = event->command_index;
  }
  sample.submission_id = event->submission_id;
  sample.executable_id = event->executable_id;
  sample.function_ordinal = event->function_ordinal;
  sample.queue_ordinal = operation->event.queue_ordinal;
  sample.stream_id = operation->event.stream_id;
  sample.start_tick = event->start_tick;
  sample.end_tick = event->end_tick;
  const iree_host_size_t result_length =
      (iree_host_size_t)iree_hal_capture_set_info(
          iree_hal_counter_profile_capture_set(profile->counters))
          ->result_length;
  const uint8_t* results = (const uint8_t*)operation->completion.samples +
                           iree_hal_amd_gpu_profile_captures_offset(operation);
  // A direct dispatch has a complete record of its own.
  const iree_host_size_t head_length =
      operation->commands ? operation->commands->results.head_length
                          : result_length;
  iree_hal_counter_profile_deliver(
      profile->counters, &sample,
      iree_make_const_byte_span(results + interval.head_offset, head_length),
      iree_make_const_byte_span(results + interval.sample_offset,
                                result_length - head_length));
}

// Hands the trace of a retired operation to the flush. |event| is the record of
// a direct dispatch, or NULL if the stream had no room for it.
static void iree_hal_amd_gpu_profile_complete_trace(
    iree_hal_amd_gpu_profile_t* profile,
    const iree_hal_amd_gpu_profile_operation_t* operation,
    const iree_hal_profile_dispatch_event_t* event) {
  iree_hal_trace_profile_t* traces = profile->traces.profile;
  iree_hal_profile_executable_trace_record_t trace =
      iree_hal_profile_executable_trace_record_default();
  trace.submission_id = operation->event.submission_id;
  trace.queue_ordinal = operation->event.queue_ordinal;
  trace.stream_id = operation->event.stream_id;
  if (operation->commands) {
    trace.command_buffer_id = operation->event.command_buffer_id;
  } else if (event) {
    trace.executable_id = event->executable_id;
    trace.function_ordinal = event->function_ordinal;
    if (profile->families & IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS) {
      trace.flags |= IREE_HAL_PROFILE_EXECUTABLE_TRACE_FLAG_DISPATCH_EVENT;
      trace.dispatch_event_id = event->event_id;
    }
  } else {
    // Without the executable's metadata nobody could decode the trace.
    iree_hal_trace_profile_lose(traces,
                                IREE_HAL_PROFILE_COLLECTION_REASON_CAPACITY);
    return;
  }
  iree_hal_amd_gpu_profile_commands_retain(operation->commands);
  profile->traced_commands = operation->commands;
  if (!iree_hal_trace_profile_deliver(
          traces, &trace, iree_const_cast_byte_span(profile->traces.result))) {
    profile->traced_commands = NULL;
    iree_hal_amd_gpu_profile_commands_release(operation->commands);
    iree_hal_trace_profile_lose(
        traces, IREE_HAL_PROFILE_COLLECTION_REASON_INVALID_RESULT);
  }
}

void iree_hal_amd_gpu_profile_operation_complete(
    iree_hal_amd_gpu_profile_t* profile,
    const iree_hal_amd_gpu_profile_operation_t* operation,
    const iree_hal_amd_gpu_profile_completion_t* completion) {
  if (!completion->count) {
    return;
  }
  iree_hal_amd_gpu_profile_stream_t* stream =
      profile->streams[operation->event.queue_ordinal];
  // Only completed native owners reach this boundary. Each retained record
  // copies its sample before invocation storage can return to the producer.
  const iree_hal_profile_dispatch_event_t* last_event = NULL;
  iree_slim_mutex_lock(&stream->mutex);
  for (uint32_t i = 0; i < completion->count; ++i) {
    const iree_hal_amd_gpu_profile_command_t* command =
        operation->commands
            ? &operation->commands->dispatches[completion->first + i]
            : NULL;
    const iree_hal_amd_gpu_profile_dispatch_t* dispatch =
        command ? &command->dispatch : &operation->dispatch;
    // A direct dispatch has the only interval of its operation.
    const iree_hal_amd_gpu_profile_interval_t interval =
        command ? command->interval : (iree_hal_amd_gpu_profile_interval_t){0};
    // Direct dispatch selection precedes sample reservation. Recorded commands
    // retain one native sample layout and select during this existing walk.
    if (operation->commands &&
        !iree_hal_amd_gpu_profile_captures_recorded(
            profile, operation->event.queue_ordinal, dispatch)) {
      continue;
    }
    uint64_t position = 0, event_id = 0;
    if (!iree_hal_profile_event_ring_try_append(&stream->dispatches, &position,
                                                &event_id)) {
      if (profile->counters) {
        iree_hal_amd_gpu_profile_complete_capture(profile, operation, interval,
                                                  NULL);
      }
      continue;
    }
    iree_hal_profile_dispatch_event_t* event =
        iree_hal_profile_event_ring_record_at(&stream->dispatches, position);
    last_event = event;
    *event = dispatch->event;
    event->event_id = event_id;
    event->submission_id = operation->event.submission_id;
    if (completion->samples) {
      const iree_hal_amd_gpu_profile_sample_t* sample =
          (const void*)((const uint8_t*)completion->samples +
                        (iree_host_size_t)i * completion->sample_stride);
      event->start_tick = sample->begin;
      event->end_tick = sample->end;
    }
    stream->metadata[position & stream->dispatches.mask] =
        (iree_hal_amd_gpu_profile_metadata_t){
            .executable = dispatch->executable,
            .commands = operation->commands,
        };
    if (operation->commands) {
      iree_hal_amd_gpu_profile_commands_retain(operation->commands);
    } else {
      iree_hal_amd_gpu_profile_executable_retain(dispatch->executable);
    }
    if (profile->counters) {
      iree_hal_amd_gpu_profile_complete_capture(profile, operation, interval,
                                                event);
    }
  }
  if (operation->traced) {
    iree_hal_amd_gpu_profile_complete_trace(profile, operation, last_event);
  }
  iree_slim_mutex_unlock(&stream->mutex);
}
