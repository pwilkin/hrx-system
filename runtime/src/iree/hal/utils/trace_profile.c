// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/utils/trace_profile.h"

#include <string.h>

#include "iree/base/threading/mutex.h"
#include "iree/hal/utils/profile_collection.h"

// Operations a session traces unless the options ask for another limit. A trace
// slows its operation down and produces megabytes of data.
#define IREE_HAL_TRACE_PROFILE_DEFAULT_LIMIT 1

// Owner of the session's result range.
typedef enum iree_hal_trace_profile_state_e {
  // Nobody; the next operation can claim it.
  IREE_HAL_TRACE_PROFILE_STATE_IDLE = 0,
  // An accepted operation that has not retired.
  IREE_HAL_TRACE_PROFILE_STATE_CLAIMED,
  // The flush. The range holds a complete trace.
  IREE_HAL_TRACE_PROFILE_STATE_READY,
} iree_hal_trace_profile_state_t;

struct iree_hal_trace_profile_t {
  // Allocator of this object, including all trailing storage.
  iree_allocator_t host_allocator;
  // Set placed around operations. Holds the stable clocks if available.
  iree_hal_capture_set_t* capture_set;
  // Session-local physical device ordinal.
  uint32_t physical_device_ordinal;
  // Format written to the trace records.
  iree_hal_profile_executable_trace_format_t format;
  // Collection record with its message in trailing storage. Used only by flush.
  iree_hal_profile_collection_t collection;

  // Owned by the holder of the result range: written by deliver, then read by
  // flush.
  struct {
    // Attribution shared by all partitions.
    iree_hal_profile_executable_trace_record_t record;
    // Borrowed result range.
    iree_const_byte_span_t result;
    // Streams within |result|, in trailing storage.
    iree_hal_capture_trace_partition_t* partitions;
    // Partitions accepted by the sink.
    uint32_t written_count;
  } trace;

  // Guards the fields below. Never held across a sink call.
  iree_slim_mutex_t mutex;
  // Owner of the result range.
  iree_hal_trace_profile_state_t state;
  // Operations the session may still trace.
  uint64_t remaining_count;
  // Identifier of the last delivered trace; the first is 1.
  uint64_t last_trace_id;
  // Operations accounted so far.
  iree_hal_profile_collection_outcome_t outcome;
};

// Returns the profile's name of a capture format, or NONE.
static iree_hal_profile_executable_trace_format_t
iree_hal_trace_profile_translate_format(iree_string_view_t format) {
  if (iree_string_view_equal(format, IREE_SV("amdgpu_att"))) {
    return IREE_HAL_PROFILE_EXECUTABLE_TRACE_FORMAT_AMDGPU_ATT;
  }
  return IREE_HAL_PROFILE_EXECUTABLE_TRACE_FORMAT_NONE;
}

// Creates the set with stable clocks, or without if the device declines them.
// |message| receives what a reader has to know about the selection.
static iree_status_t iree_hal_trace_profile_create_set(
    const iree_hal_trace_profile_params_t* params,
    iree_string_builder_t* message, iree_hal_capture_set_t** out_capture_set) {
  const iree_hal_profile_trace_options_t* options =
      &params->options->executable_traces;
  iree_hal_capture_set_params_t set_params = {
      .kind = IREE_HAL_CAPTURE_KIND_EXECUTION_TRACE,
      .flags = IREE_HAL_CAPTURE_SET_FLAG_STABLE_CLOCKS,
      .trace =
          {
              .partition_length = options->partition_length,
              .selections = options->selections,
          },
  };
  for (iree_host_size_t i = 0; i < options->selections.count; ++i) {
    const iree_string_pair_t selection = options->selections.pairs[i];
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        message, "%s%.*s=%.*s", i ? ", " : "", (int)selection.key.size,
        selection.key.data, (int)selection.value.size, selection.value.data));
  }
  iree_status_t clock_status = iree_hal_capture_set_create(
      params->queue_family, &set_params, out_capture_set);
  if (iree_status_is_ok(clock_status)) {
    return iree_ok_status();
  }
  // Every other reason to reject the set also rejects this one.
  set_params.flags = IREE_HAL_CAPTURE_SET_FLAG_NONE;
  iree_status_t status = iree_hal_capture_set_create(
      params->queue_family, &set_params, out_capture_set);
  if (!iree_status_is_ok(status)) {
    iree_status_free(clock_status);
    return status;
  }
  return iree_hal_profile_collection_append_clock_failure(clock_status,
                                                          message);
}

// Allocates the object around |capture_set|, which it takes over on success.
static iree_status_t iree_hal_trace_profile_allocate(
    const iree_hal_trace_profile_params_t* params, iree_string_view_t message,
    iree_hal_capture_set_t* capture_set, iree_allocator_t host_allocator,
    iree_hal_trace_profile_t** out_profile) {
  const iree_hal_capture_set_info_t* info =
      iree_hal_capture_set_info(capture_set);
  const iree_hal_profile_executable_trace_format_t format =
      iree_hal_trace_profile_translate_format(info->trace.format);
  if (format == IREE_HAL_PROFILE_EXECUTABLE_TRACE_FORMAT_NONE) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "profiles have no name for trace format %.*s",
                            (int)info->trace.format.size,
                            info->trace.format.data);
  }
  iree_host_size_t total_size = 0;
  iree_host_size_t partitions_offset = 0;
  iree_host_size_t message_offset = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      sizeof(iree_hal_trace_profile_t), &total_size,
      IREE_STRUCT_FIELD(info->trace.partition_count,
                        iree_hal_capture_trace_partition_t, &partitions_offset),
      IREE_STRUCT_FIELD(message.size, char, &message_offset)));
  iree_hal_trace_profile_t* profile = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, total_size, (void**)&profile));
  profile->host_allocator = host_allocator;
  profile->capture_set = capture_set;
  profile->physical_device_ordinal = params->physical_device_ordinal;
  profile->format = format;
  profile->trace.partitions =
      (iree_hal_capture_trace_partition_t*)((uint8_t*)profile +
                                            partitions_offset);
  char* message_storage = (char*)profile + message_offset;
  if (message.size) {
    memcpy(message_storage, message.data, message.size);
  }

  const uint64_t max_trace_count =
      params->options->executable_traces.max_trace_count;
  profile->remaining_count =
      max_trace_count ? max_trace_count : IREE_HAL_TRACE_PROFILE_DEFAULT_LIMIT;
  iree_hal_profile_collection_initialize(
      IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_TRACES,
      params->physical_device_ordinal, profile->remaining_count,
      iree_make_string_view(message_storage, message.size),
      &profile->collection);
  iree_hal_profile_collection_record_t* record = &profile->collection.record;
  record->attribution = params->attribution;
  if (iree_any_bit_set(info->flags, IREE_HAL_CAPTURE_SET_FLAG_STABLE_CLOCKS)) {
    record->flags |= IREE_HAL_PROFILE_COLLECTION_FLAG_STABLE_CLOCKS;
  }
  if (params->detects_contention) {
    record->flags |= IREE_HAL_PROFILE_COLLECTION_FLAG_DETECTS_CONTENTION;
  }
  if (!info->trace.is_verified) {
    record->flags |= IREE_HAL_PROFILE_COLLECTION_FLAG_UNVERIFIED;
  }
  iree_slim_mutex_initialize(&profile->mutex);
  *out_profile = profile;
  return iree_ok_status();
}

iree_status_t iree_hal_trace_profile_create(
    const iree_hal_trace_profile_params_t* params,
    iree_allocator_t host_allocator, iree_hal_trace_profile_t** out_profile) {
  IREE_ASSERT_ARGUMENT(params);
  IREE_ASSERT_ARGUMENT(out_profile);
  *out_profile = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_string_builder_t message;
  iree_string_builder_initialize(host_allocator, &message);
  iree_hal_capture_set_t* capture_set = NULL;
  iree_status_t status =
      iree_hal_trace_profile_create_set(params, &message, &capture_set);
  if (iree_status_is_ok(status)) {
    status = iree_hal_trace_profile_allocate(
        params, iree_string_builder_view(&message), capture_set, host_allocator,
        out_profile);
  }
  if (!iree_status_is_ok(status)) {
    iree_hal_capture_set_release(capture_set);
  }
  iree_string_builder_deinitialize(&message);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

void iree_hal_trace_profile_free(iree_hal_trace_profile_t* profile) {
  if (!profile) {
    return;
  }
  const iree_allocator_t host_allocator = profile->host_allocator;
  iree_hal_capture_set_release(profile->capture_set);
  iree_slim_mutex_deinitialize(&profile->mutex);
  iree_allocator_free(host_allocator, profile);
}

iree_hal_capture_set_t* iree_hal_trace_profile_capture_set(
    const iree_hal_trace_profile_t* profile) {
  return profile->capture_set;
}

bool iree_hal_trace_profile_claim(iree_hal_trace_profile_t* profile) {
  bool claimed = false;
  iree_slim_mutex_lock(&profile->mutex);
  if (!profile->remaining_count) {
    profile->outcome.reasons |= IREE_HAL_PROFILE_COLLECTION_REASON_LIMIT;
    ++profile->outcome.skipped_count;
  } else if (profile->state != IREE_HAL_TRACE_PROFILE_STATE_IDLE) {
    profile->outcome.reasons |= IREE_HAL_PROFILE_COLLECTION_REASON_BUSY;
    ++profile->outcome.skipped_count;
  } else {
    --profile->remaining_count;
    profile->state = IREE_HAL_TRACE_PROFILE_STATE_CLAIMED;
    claimed = true;
  }
  iree_slim_mutex_unlock(&profile->mutex);
  return claimed;
}

void iree_hal_trace_profile_cancel(iree_hal_trace_profile_t* profile) {
  iree_slim_mutex_lock(&profile->mutex);
  IREE_ASSERT_EQ(profile->state, IREE_HAL_TRACE_PROFILE_STATE_CLAIMED);
  ++profile->remaining_count;
  profile->state = IREE_HAL_TRACE_PROFILE_STATE_IDLE;
  iree_slim_mutex_unlock(&profile->mutex);
}

bool iree_hal_trace_profile_deliver(
    iree_hal_trace_profile_t* profile,
    const iree_hal_profile_executable_trace_record_t* trace,
    iree_const_byte_span_t result) {
  iree_hal_capture_result_flags_t result_flags =
      IREE_HAL_CAPTURE_RESULT_FLAG_NONE;
  iree_status_t status = iree_hal_capture_set_decode_trace(
      profile->capture_set, result,
      iree_hal_capture_set_info(profile->capture_set)->trace.partition_count,
      profile->trace.partitions, &result_flags);
  if (!iree_status_is_ok(status)) {
    iree_status_free(status);
    return false;
  }
  const bool contended =
      iree_any_bit_set(result_flags, IREE_HAL_CAPTURE_RESULT_FLAG_CONTENDED);
  iree_hal_profile_executable_trace_record_t* record = &profile->trace.record;
  *record = *trace;
  record->record_length = sizeof(*record);
  record->format = profile->format;
  record->physical_device_ordinal = profile->physical_device_ordinal;
  if (contended) {
    record->flags |= IREE_HAL_PROFILE_EXECUTABLE_TRACE_FLAG_CONTENDED;
  }
  profile->trace.result = result;
  profile->trace.written_count = 0;

  iree_slim_mutex_lock(&profile->mutex);
  IREE_ASSERT_EQ(profile->state, IREE_HAL_TRACE_PROFILE_STATE_CLAIMED);
  record->trace_id = ++profile->last_trace_id;
  ++profile->outcome.delivered_count;
  profile->outcome.contended_count += contended ? 1 : 0;
  profile->state = IREE_HAL_TRACE_PROFILE_STATE_READY;
  iree_slim_mutex_unlock(&profile->mutex);
  return true;
}

void iree_hal_trace_profile_lose(
    iree_hal_trace_profile_t* profile,
    iree_hal_profile_collection_reasons_t reasons) {
  iree_slim_mutex_lock(&profile->mutex);
  IREE_ASSERT_EQ(profile->state, IREE_HAL_TRACE_PROFILE_STATE_CLAIMED);
  profile->outcome.reasons |= reasons;
  ++profile->outcome.lost_count;
  profile->state = IREE_HAL_TRACE_PROFILE_STATE_IDLE;
  iree_slim_mutex_unlock(&profile->mutex);
}

void iree_hal_trace_profile_skip(
    iree_hal_trace_profile_t* profile,
    iree_hal_profile_collection_reasons_t reasons) {
  iree_slim_mutex_lock(&profile->mutex);
  profile->outcome.reasons |= reasons;
  ++profile->outcome.skipped_count;
  iree_slim_mutex_unlock(&profile->mutex);
}

bool iree_hal_trace_profile_is_ready(iree_hal_trace_profile_t* profile) {
  iree_slim_mutex_lock(&profile->mutex);
  const bool ready = profile->state == IREE_HAL_TRACE_PROFILE_STATE_READY;
  iree_slim_mutex_unlock(&profile->mutex);
  return ready;
}

// Writes the stream of one partition behind its record.
static iree_status_t iree_hal_trace_profile_write_partition(
    const iree_hal_trace_profile_t* profile,
    const iree_hal_capture_trace_partition_t* partition,
    iree_hal_profile_sink_t* sink,
    const iree_hal_profile_chunk_metadata_t* base_metadata) {
  iree_hal_profile_executable_trace_record_t record = profile->trace.record;
  record.shader_engine = partition->ordinal;
  record.data_length = partition->length;
  iree_hal_profile_chunk_metadata_t metadata = *base_metadata;
  metadata.content_type = IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLE_TRACES;
  metadata.queue_ordinal = record.queue_ordinal;
  metadata.stream_id = record.stream_id;
  if (iree_any_bit_set(partition->flags,
                       IREE_HAL_CAPTURE_TRACE_PARTITION_FLAG_TRUNCATED)) {
    record.flags |= IREE_HAL_PROFILE_EXECUTABLE_TRACE_FLAG_TRUNCATED;
    metadata.flags |= IREE_HAL_PROFILE_CHUNK_FLAG_TRUNCATED;
  }
  if (iree_any_bit_set(partition->flags,
                       IREE_HAL_CAPTURE_TRACE_PARTITION_FLAG_INCOMPLETE)) {
    record.flags |= IREE_HAL_PROFILE_EXECUTABLE_TRACE_FLAG_INCOMPLETE;
    metadata.flags |= IREE_HAL_PROFILE_CHUNK_FLAG_TRUNCATED;
  }
  if (partition->dropped_count) {
    metadata.flags |= IREE_HAL_PROFILE_CHUNK_FLAG_TRUNCATED;
    metadata.dropped_record_count = partition->dropped_count;
  }
  const iree_const_byte_span_t spans[] = {
      iree_make_const_byte_span(&record, sizeof(record)),
      iree_make_const_byte_span(profile->trace.result.data + partition->offset,
                                (iree_host_size_t)partition->length),
  };
  return iree_hal_profile_sink_write(sink, &metadata, partition->length ? 2 : 1,
                                     spans);
}

iree_status_t iree_hal_trace_profile_flush(
    iree_hal_trace_profile_t* profile, iree_hal_profile_sink_t* sink,
    const iree_hal_profile_chunk_metadata_t* metadata, bool ready) {
  if (ready) {
    const uint32_t partition_count =
        iree_hal_capture_set_info(profile->capture_set)->trace.partition_count;
    while (profile->trace.written_count < partition_count) {
      IREE_RETURN_IF_ERROR(iree_hal_trace_profile_write_partition(
          profile, &profile->trace.partitions[profile->trace.written_count],
          sink, metadata));
      ++profile->trace.written_count;
    }
  }
  iree_slim_mutex_lock(&profile->mutex);
  const iree_hal_profile_collection_outcome_t outcome = profile->outcome;
  iree_slim_mutex_unlock(&profile->mutex);
  return iree_hal_profile_collection_flush(&profile->collection, &outcome, sink,
                                           metadata);
}

void iree_hal_trace_profile_recycle(iree_hal_trace_profile_t* profile) {
  iree_slim_mutex_lock(&profile->mutex);
  IREE_ASSERT_EQ(profile->state, IREE_HAL_TRACE_PROFILE_STATE_READY);
  profile->state = IREE_HAL_TRACE_PROFILE_STATE_IDLE;
  iree_slim_mutex_unlock(&profile->mutex);
}
