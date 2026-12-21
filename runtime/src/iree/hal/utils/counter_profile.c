// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/utils/counter_profile.h"

#include <inttypes.h>
#include <string.h>

#include "iree/base/internal/math.h"
#include "iree/base/threading/mutex.h"
#include "iree/hal/utils/profile_event_ring.h"

// Samples a session keeps unless the options ask for another limit.
#define IREE_HAL_COUNTER_PROFILE_DEFAULT_LIMIT 4096

// Most bytes of decoded samples held between two flushes.
#define IREE_HAL_COUNTER_PROFILE_MAX_STORAGE (64 * 1024 * 1024)

// A session has one counter set, so its identifier is fixed.
#define IREE_HAL_COUNTER_PROFILE_SET_ID 1

// Description of one selected counter. Strings are borrowed from the device
// except |name|, which is the common metric name when that selected it.
typedef struct iree_hal_counter_profile_counter_t {
  // Counter as enumerated by the family.
  iree_hal_capture_counter_info_t info;
  // Name written to the profile.
  iree_string_view_t name;
} iree_hal_counter_profile_counter_t;

// Everything known about the retired dispatches that matched the request.
typedef struct iree_hal_counter_profile_outcome_t {
  // Union of the reasons given to skip and lose.
  iree_hal_profile_collection_reasons_t reasons;
  // Dispatches whose sample was kept.
  uint64_t delivered_count;
  // Dispatches that ran unmeasured.
  uint64_t skipped_count;
  // Dispatches whose measurement was discarded.
  uint64_t lost_count;
  // Kept samples that another user of the counters may have affected.
  uint64_t contended_count;
} iree_hal_counter_profile_outcome_t;

struct iree_hal_counter_profile_t {
  // Shared by the session and the recordings made during it.
  iree_atomic_ref_count_t ref_count;
  // Allocator of this object, including all trailing storage.
  iree_allocator_t host_allocator;
  // Set recorded around dispatches. Requires no device state of its own.
  iree_hal_capture_set_t* capture_set;
  // Set that keeps the clocks stable, or NULL. Released by end.
  iree_hal_capture_set_t* clock_set;
  // Session-local physical device ordinal.
  uint32_t physical_device_ordinal;
  // Immutable predicates with the queue predicate removed. The pattern lives in
  // trailing storage.
  iree_hal_profile_capture_filter_t filter;
  // Collection facts fixed at creation; counts and state are left zero.
  iree_hal_profile_collection_record_t collection;
  // Explanation following the collection record, in trailing storage.
  iree_string_view_t message;
  // Name of the counter set, in trailing storage.
  iree_string_view_t set_name;
  // Selected counters in set order, in trailing storage.
  iree_hal_counter_profile_counter_t* counters;
  // Number of entries in |counters|.
  iree_host_size_t counter_count;
  // Whether the sink accepted the counter descriptions. Used only by flush.
  bool described;
  // Whether the sink accepted |emitted_outcome|. Used only by flush.
  bool outcome_emitted;
  // Last outcome accepted by the sink. Used only by flush.
  iree_hal_counter_profile_outcome_t emitted_outcome;

  // Guards the fields below. Never held across a sink call.
  iree_slim_mutex_t mutex;
  // Samples the session may still measure.
  uint64_t remaining_count;
  // Dispatches accounted so far.
  iree_hal_counter_profile_outcome_t outcome;
  // Kept samples: a sample record followed by its values.
  iree_hal_profile_event_ring_t samples;
};

//===----------------------------------------------------------------------===//
// Counter selection
//===----------------------------------------------------------------------===//

static bool iree_hal_counter_profile_is_verified(
    const iree_hal_capture_counter_info_t* info) {
  return iree_any_bit_set(info->flags, IREE_HAL_CAPTURE_COUNTER_FLAG_VERIFIED);
}

// Returns the best counter of |metric|: the first one the implementation
// verified, otherwise the first one. Returns NULL if there is none.
static const iree_hal_capture_counter_info_t*
iree_hal_counter_profile_find_metric(
    iree_host_size_t info_count, const iree_hal_capture_counter_info_t* infos,
    iree_hal_capture_metric_t metric) {
  const iree_hal_capture_counter_info_t* match = NULL;
  for (iree_host_size_t i = 0; i < info_count; ++i) {
    if (infos[i].metric != metric ||
        infos[i].value_type != IREE_HAL_CAPTURE_VALUE_TYPE_UINT64) {
      continue;
    }
    if (iree_hal_counter_profile_is_verified(&infos[i])) {
      return &infos[i];
    }
    if (!match) {
      match = &infos[i];
    }
  }
  return match;
}

// Resolves a requested name, preferring the implementation's own names.
static iree_status_t iree_hal_counter_profile_resolve_name(
    iree_host_size_t info_count, const iree_hal_capture_counter_info_t* infos,
    iree_string_view_t name, iree_hal_counter_profile_counter_t* out_counter) {
  for (iree_host_size_t i = 0; i < info_count; ++i) {
    if (!iree_string_view_equal(infos[i].name, name)) {
      continue;
    }
    if (infos[i].value_type != IREE_HAL_CAPTURE_VALUE_TYPE_UINT64) {
      return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                              "counter `%.*s` has fractional values, which "
                              "counter samples cannot hold",
                              (int)name.size, name.data);
    }
    *out_counter = (iree_hal_counter_profile_counter_t){
        .info = infos[i],
        .name = infos[i].name,
    };
    return iree_ok_status();
  }
  for (iree_hal_capture_metric_t metric = IREE_HAL_CAPTURE_METRIC_NATIVE + 1;
       metric < IREE_HAL_CAPTURE_METRIC_COUNT; ++metric) {
    const iree_string_view_t metric_name = iree_hal_capture_metric_name(metric);
    if (!iree_string_view_equal(metric_name, name)) {
      continue;
    }
    const iree_hal_capture_counter_info_t* info =
        iree_hal_counter_profile_find_metric(info_count, infos, metric);
    if (info) {
      *out_counter = (iree_hal_counter_profile_counter_t){
          .info = *info,
          .name = metric_name,
      };
      return iree_ok_status();
    }
  }
  return iree_make_status(IREE_STATUS_UNAVAILABLE,
                          "the device has no counter `%.*s`", (int)name.size,
                          name.data);
}

static iree_status_t iree_hal_counter_profile_create_set(
    const iree_hal_queue_family_t* queue_family,
    iree_hal_capture_set_flags_t flags, iree_host_size_t counter_count,
    const iree_hal_counter_profile_counter_t* counters,
    iree_allocator_t host_allocator, iree_hal_capture_set_t** out_capture_set) {
  iree_hal_capture_counter_id_t* counter_ids = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc_array(host_allocator, counter_count,
                                  sizeof(*counter_ids), (void**)&counter_ids));
  for (iree_host_size_t i = 0; i < counter_count; ++i) {
    counter_ids[i] = counters[i].info.id;
  }
  const iree_hal_capture_set_params_t params = {
      .flags = flags,
      .counter_count = counter_count,
      .counter_ids = counter_ids,
  };
  iree_status_t status =
      iree_hal_capture_set_create(queue_family, &params, out_capture_set);
  iree_allocator_free(host_allocator, counter_ids);
  return status;
}

// Selects the counters of |selection|, or the default ones, and creates the set
// that captures them. |counters| holds |*inout_count| entries.
static iree_status_t iree_hal_counter_profile_select(
    const iree_hal_queue_family_t* queue_family,
    const iree_hal_profile_counter_set_selection_t* selection,
    iree_host_size_t info_count, const iree_hal_capture_counter_info_t* infos,
    iree_allocator_t host_allocator,
    iree_hal_counter_profile_counter_t* counters, iree_host_size_t* inout_count,
    iree_hal_capture_set_t** out_capture_set) {
  iree_host_size_t count = 0;
  if (selection && selection->counter_name_count) {
    for (; count < selection->counter_name_count; ++count) {
      IREE_RETURN_IF_ERROR(iree_hal_counter_profile_resolve_name(
          info_count, infos, selection->counter_names[count],
          &counters[count]));
    }
    *inout_count = count;
    return iree_hal_counter_profile_create_set(
        queue_family, IREE_HAL_CAPTURE_SET_FLAG_NONE, count, counters,
        host_allocator, out_capture_set);
  }

  for (iree_hal_capture_metric_t metric = IREE_HAL_CAPTURE_METRIC_NATIVE + 1;
       metric < IREE_HAL_CAPTURE_METRIC_COUNT; ++metric) {
    const iree_hal_capture_counter_info_t* info =
        iree_hal_counter_profile_find_metric(info_count, infos, metric);
    if (info) {
      counters[count++] = (iree_hal_counter_profile_counter_t){
          .info = *info,
          .name = iree_hal_capture_metric_name(metric),
      };
    }
  }
  if (!count) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "the device has no default counters; name the "
                            "counters to sample");
  }
  // The default selection is best effort: drop the last metric while the
  // hardware cannot count all of them together.
  iree_status_t status = iree_hal_counter_profile_create_set(
      queue_family, IREE_HAL_CAPTURE_SET_FLAG_NONE, count, counters,
      host_allocator, out_capture_set);
  while (iree_status_is_resource_exhausted(status) && count > 1) {
    iree_status_free(status);
    --count;
    status = iree_hal_counter_profile_create_set(
        queue_family, IREE_HAL_CAPTURE_SET_FLAG_NONE, count, counters,
        host_allocator, out_capture_set);
  }
  *inout_count = count;
  return status;
}

static iree_status_t iree_hal_counter_profile_query_counters(
    const iree_hal_queue_family_t* queue_family,
    iree_allocator_t host_allocator, iree_host_size_t* out_count,
    iree_hal_capture_counter_info_t** out_infos) {
  *out_count = 0;
  *out_infos = NULL;
  iree_host_size_t count = 0;
  iree_status_t status =
      iree_hal_capture_query_counters(queue_family, 0, NULL, &count);
  if (iree_status_is_out_of_range(status)) {
    iree_status_free(status);
    status = iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(status);
  iree_hal_capture_counter_info_t* infos = NULL;
  if (count) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
        host_allocator, count, sizeof(*infos), (void**)&infos));
    status =
        iree_hal_capture_query_counters(queue_family, count, infos, &count);
  }
  if (iree_status_is_ok(status)) {
    *out_count = count;
    *out_infos = infos;
  } else {
    iree_allocator_free(host_allocator, infos);
  }
  return status;
}

//===----------------------------------------------------------------------===//
// iree_hal_counter_profile_t
//===----------------------------------------------------------------------===//

// Returns how many records of |record_size| bytes to hold for |limit| samples.
static iree_host_size_t iree_hal_counter_profile_sample_capacity(
    uint64_t limit, iree_host_size_t record_size) {
  const uint64_t max_count =
      iree_max((uint64_t)1, IREE_HAL_COUNTER_PROFILE_MAX_STORAGE / record_size);
  uint64_t capacity =
      iree_math_round_up_to_pow2_u64(iree_min(limit, max_count));
  if (capacity > max_count) {
    capacity /= 2;
  }
  return (iree_host_size_t)capacity;
}

// Copies |source| to |*inout_target| and advances the target.
static iree_string_view_t iree_hal_counter_profile_copy_string(
    iree_string_view_t source, char** inout_target) {
  char* target = *inout_target;
  if (source.size) {
    memcpy(target, source.data, source.size);
  }
  *inout_target += source.size;
  return iree_make_string_view(target, source.size);
}

// Allocates the object around an existing selection. Takes over the capture set
// references on success only.
static iree_status_t iree_hal_counter_profile_allocate(
    const iree_hal_counter_profile_params_t* params,
    iree_string_view_t set_name, iree_string_view_t message,
    iree_host_size_t counter_count,
    const iree_hal_counter_profile_counter_t* counters,
    iree_hal_capture_set_t* capture_set, iree_hal_capture_set_t* clock_set,
    iree_allocator_t host_allocator, iree_hal_counter_profile_t** out_profile) {
  const iree_hal_device_profiling_options_t* options = params->options;
  const uint64_t limit = options->counter_samples.max_sample_count
                             ? options->counter_samples.max_sample_count
                             : IREE_HAL_COUNTER_PROFILE_DEFAULT_LIMIT;
  const iree_host_size_t value_count =
      iree_hal_capture_set_info(capture_set)->value_count;
  iree_host_size_t values_size = 0;
  iree_host_size_t record_size = 0;
  if (IREE_UNLIKELY(
          !iree_host_size_checked_mul(
              value_count, sizeof(iree_hal_capture_value_t), &values_size) ||
          !iree_host_size_checked_add(
              sizeof(iree_hal_profile_counter_sample_record_t), values_size,
              &record_size) ||
          record_size > UINT32_MAX)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "counter sample record overflows");
  }
  const iree_host_size_t capacity =
      iree_hal_counter_profile_sample_capacity(limit, record_size);
  const iree_string_view_t pattern =
      iree_any_bit_set(
          options->capture_filter.flags,
          IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_EXECUTABLE_FUNCTION_PATTERN)
          ? options->capture_filter.executable_function_pattern
          : iree_string_view_empty();

  iree_host_size_t total_size = 0;
  iree_host_size_t counters_offset = 0;
  iree_host_size_t samples_offset = 0;
  iree_host_size_t strings_offset = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      sizeof(iree_hal_counter_profile_t), &total_size,
      IREE_STRUCT_FIELD(counter_count, iree_hal_counter_profile_counter_t,
                        &counters_offset),
      IREE_STRUCT_ARRAY_FIELD_ALIGNED(capacity, record_size, uint8_t, 8,
                                      &samples_offset),
      IREE_STRUCT_FIELD(set_name.size + message.size + pattern.size, char,
                        &strings_offset)));
  iree_hal_counter_profile_t* profile = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, total_size, (void**)&profile));
  iree_atomic_ref_count_init(&profile->ref_count);
  profile->host_allocator = host_allocator;
  profile->capture_set = capture_set;
  profile->clock_set = clock_set;
  profile->physical_device_ordinal = params->physical_device_ordinal;

  char* strings = (char*)profile + strings_offset;
  profile->set_name = iree_hal_counter_profile_copy_string(set_name, &strings);
  profile->message = iree_hal_counter_profile_copy_string(message, &strings);
  profile->filter = options->capture_filter;
  profile->filter.flags &= ~IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_QUEUE_ORDINAL;
  profile->filter.executable_function_pattern =
      iree_hal_counter_profile_copy_string(pattern, &strings);

  profile->counters = (iree_hal_counter_profile_counter_t*)((uint8_t*)profile +
                                                            counters_offset);
  profile->counter_count = counter_count;
  memcpy(profile->counters, counters, counter_count * sizeof(*counters));

  iree_hal_profile_collection_record_t* collection = &profile->collection;
  *collection = iree_hal_profile_collection_record_default();
  collection->record_length += (uint32_t)message.size;
  collection->message_length = (uint32_t)message.size;
  collection->data_family = IREE_HAL_DEVICE_PROFILING_DATA_COUNTER_SAMPLES;
  collection->counter_set_id = IREE_HAL_COUNTER_PROFILE_SET_ID;
  collection->physical_device_ordinal = params->physical_device_ordinal;
  collection->operation_limit = limit;
  collection->attribution = IREE_HAL_PROFILE_COLLECTION_ATTRIBUTION_OPERATION;
  if (clock_set) {
    collection->flags |= IREE_HAL_PROFILE_COLLECTION_FLAG_STABLE_CLOCKS;
  }
  if (params->detects_contention) {
    collection->flags |= IREE_HAL_PROFILE_COLLECTION_FLAG_DETECTS_CONTENTION;
  }
  for (iree_host_size_t i = 0; i < counter_count; ++i) {
    if (counters[i].info.attribution == IREE_HAL_CAPTURE_ATTRIBUTION_DEVICE) {
      collection->attribution = IREE_HAL_PROFILE_COLLECTION_ATTRIBUTION_DEVICE;
    }
    if (!iree_hal_counter_profile_is_verified(&counters[i].info)) {
      collection->flags |= IREE_HAL_PROFILE_COLLECTION_FLAG_UNVERIFIED;
    }
  }

  iree_slim_mutex_initialize(&profile->mutex);
  profile->remaining_count = limit;
  iree_hal_profile_event_ring_initialize((uint8_t*)profile + samples_offset,
                                         record_size, capacity,
                                         &profile->samples);
  *out_profile = profile;
  return iree_ok_status();
}

iree_status_t iree_hal_counter_profile_create(
    const iree_hal_counter_profile_params_t* params,
    iree_allocator_t host_allocator, iree_hal_counter_profile_t** out_profile) {
  IREE_ASSERT_ARGUMENT(params);
  IREE_ASSERT_ARGUMENT(out_profile);
  *out_profile = NULL;
  const iree_hal_device_profiling_options_t* options = params->options;
  if (IREE_UNLIKELY(options->counter_set_count > 1)) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "counter sampling supports one counter set per "
                            "session but %" PRIhsz " were requested",
                            options->counter_set_count);
  }
  const iree_hal_profile_counter_set_selection_t* selection =
      options->counter_set_count ? &options->counter_sets[0] : NULL;
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_host_size_t info_count = 0;
  iree_hal_capture_counter_info_t* infos = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_counter_profile_query_counters(
              params->queue_family, host_allocator, &info_count, &infos));

  iree_host_size_t counter_count =
      iree_max(selection ? selection->counter_name_count : 0,
               (iree_host_size_t)IREE_HAL_CAPTURE_METRIC_COUNT);
  iree_hal_counter_profile_counter_t* counters = NULL;
  iree_status_t status = iree_allocator_malloc_array(
      host_allocator, counter_count, sizeof(*counters), (void**)&counters);
  iree_hal_capture_set_t* capture_set = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_hal_counter_profile_select(
        params->queue_family, selection, info_count, infos, host_allocator,
        counters, &counter_count, &capture_set);
  }

  // Recordings retain the first set, so it must not hold device state past the
  // session. A second set holds the clocks and is released when the session
  // ends.
  iree_hal_capture_set_t* clock_set = NULL;
  char message[256] = {0};
  iree_host_size_t message_length = 0;
  if (iree_status_is_ok(status)) {
    iree_status_t clock_status = iree_hal_counter_profile_create_set(
        params->queue_family, IREE_HAL_CAPTURE_SET_FLAG_STABLE_CLOCKS,
        counter_count, counters, host_allocator, &clock_set);
    if (!iree_status_is_ok(clock_status)) {
      const iree_string_view_t reason = iree_status_message(clock_status);
      const int length = iree_snprintf(
          message, sizeof(message), "clocks were not held stable: %s; %.*s",
          iree_status_code_string(iree_status_code(clock_status)),
          (int)iree_min(reason.size, sizeof(message)), reason.data);
      message_length =
          iree_min((iree_host_size_t)iree_max(length, 0), sizeof(message) - 1);
      iree_status_free(clock_status);
    }
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_counter_profile_allocate(
        params,
        selection && selection->name.size ? selection->name
                                          : IREE_SV("counters"),
        iree_make_string_view(message, message_length), counter_count, counters,
        capture_set, clock_set, host_allocator, out_profile);
  }
  if (!iree_status_is_ok(status)) {
    iree_hal_capture_set_release(clock_set);
    iree_hal_capture_set_release(capture_set);
  }
  iree_allocator_free(host_allocator, counters);
  iree_allocator_free(host_allocator, infos);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

void iree_hal_counter_profile_retain(iree_hal_counter_profile_t* profile) {
  if (profile) {
    iree_atomic_ref_count_inc(&profile->ref_count);
  }
}

void iree_hal_counter_profile_release(iree_hal_counter_profile_t* profile) {
  if (profile && iree_atomic_ref_count_dec(&profile->ref_count) == 1) {
    const iree_allocator_t host_allocator = profile->host_allocator;
    iree_hal_capture_set_release(profile->clock_set);
    iree_hal_capture_set_release(profile->capture_set);
    iree_slim_mutex_deinitialize(&profile->mutex);
    iree_allocator_free(host_allocator, profile);
  }
}

iree_hal_capture_set_t* iree_hal_counter_profile_capture_set(
    const iree_hal_counter_profile_t* profile) {
  return profile->capture_set;
}

uint64_t iree_hal_counter_profile_limit(
    const iree_hal_counter_profile_t* profile) {
  return profile->collection.operation_limit;
}

bool iree_hal_counter_profile_selects(const iree_hal_counter_profile_t* profile,
                                      uint64_t command_buffer_id,
                                      uint32_t command_index,
                                      iree_string_view_t function_name) {
  const iree_hal_profile_capture_filter_t* filter = &profile->filter;
  return iree_hal_profile_capture_filter_matches_location(
             filter, command_buffer_id, command_index,
             profile->physical_device_ordinal, /*queue_ordinal=*/0) &&
         (!iree_any_bit_set(
              filter->flags,
              IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_EXECUTABLE_FUNCTION_PATTERN) ||
          iree_string_view_match_pattern(function_name,
                                         filter->executable_function_pattern));
}

uint32_t iree_hal_counter_profile_reserve(iree_hal_counter_profile_t* profile,
                                          uint32_t count) {
  iree_slim_mutex_lock(&profile->mutex);
  const uint32_t granted =
      (uint32_t)iree_min((uint64_t)count, profile->remaining_count);
  profile->remaining_count -= granted;
  iree_slim_mutex_unlock(&profile->mutex);
  return granted;
}

void iree_hal_counter_profile_deliver(
    iree_hal_counter_profile_t* profile,
    const iree_hal_profile_counter_sample_record_t* sample,
    iree_const_byte_span_t result) {
  const iree_host_size_t value_count =
      iree_hal_capture_set_info(profile->capture_set)->value_count;
  iree_hal_counter_profile_outcome_t* outcome = &profile->outcome;
  iree_slim_mutex_lock(&profile->mutex);
  iree_hal_profile_event_ring_t* samples = &profile->samples;
  if (!iree_hal_profile_event_ring_available_capacity(samples)) {
    ++samples->dropped_record_count;
    outcome->reasons |= IREE_HAL_PROFILE_COLLECTION_REASON_CAPACITY;
    ++outcome->lost_count;
    iree_slim_mutex_unlock(&profile->mutex);
    return;
  }
  // Decode into the next free slot and publish it only when it is complete.
  iree_hal_profile_counter_sample_record_t* record =
      iree_hal_profile_event_ring_record_at(samples, samples->write_position);
  iree_hal_capture_result_flags_t result_flags =
      IREE_HAL_CAPTURE_RESULT_FLAG_NONE;
  iree_status_t status = iree_hal_capture_set_decode(
      profile->capture_set, result, value_count,
      (iree_hal_capture_value_t*)(record + 1), &result_flags);
  if (iree_status_is_ok(status)) {
    uint64_t position = 0;
    uint64_t sample_id = 0;
    iree_hal_profile_event_ring_try_append(samples, &position, &sample_id);
    *record = *sample;
    record->record_length = (uint32_t)samples->record_size;
    record->sample_id = sample_id;
    record->counter_set_id = IREE_HAL_COUNTER_PROFILE_SET_ID;
    record->physical_device_ordinal = profile->physical_device_ordinal;
    record->sample_value_count = (uint32_t)value_count;
    ++outcome->delivered_count;
    if (iree_any_bit_set(result_flags,
                         IREE_HAL_CAPTURE_RESULT_FLAG_CONTENDED)) {
      record->flags |= IREE_HAL_PROFILE_COUNTER_SAMPLE_FLAG_CONTENDED;
      ++outcome->contended_count;
    }
  } else {
    outcome->reasons |= IREE_HAL_PROFILE_COLLECTION_REASON_INVALID_RESULT;
    ++outcome->lost_count;
  }
  iree_slim_mutex_unlock(&profile->mutex);
  iree_status_free(status);
}

void iree_hal_counter_profile_skip(
    iree_hal_counter_profile_t* profile,
    iree_hal_profile_collection_reasons_t reasons, uint64_t count) {
  if (!count) {
    return;
  }
  iree_slim_mutex_lock(&profile->mutex);
  profile->outcome.reasons |= reasons;
  profile->outcome.skipped_count += count;
  iree_slim_mutex_unlock(&profile->mutex);
}

void iree_hal_counter_profile_lose(
    iree_hal_counter_profile_t* profile,
    iree_hal_profile_collection_reasons_t reasons, uint64_t count) {
  if (!count) {
    return;
  }
  iree_slim_mutex_lock(&profile->mutex);
  profile->outcome.reasons |= reasons;
  profile->outcome.lost_count += count;
  iree_slim_mutex_unlock(&profile->mutex);
}

uint64_t iree_hal_counter_profile_position(
    iree_hal_counter_profile_t* profile) {
  iree_slim_mutex_lock(&profile->mutex);
  const uint64_t position = profile->samples.write_position;
  iree_slim_mutex_unlock(&profile->mutex);
  return position;
}

//===----------------------------------------------------------------------===//
// Output
//===----------------------------------------------------------------------===//

static iree_status_t iree_hal_counter_profile_write(
    iree_hal_profile_sink_t* sink,
    const iree_hal_profile_chunk_metadata_t* base_metadata,
    iree_string_view_t content_type, iree_host_size_t span_count,
    const iree_const_byte_span_t* spans) {
  iree_hal_profile_chunk_metadata_t metadata = *base_metadata;
  metadata.content_type = content_type;
  return iree_hal_profile_sink_write(sink, &metadata, span_count, spans);
}

static iree_hal_profile_counter_unit_t iree_hal_counter_profile_unit(
    iree_hal_capture_unit_t unit) {
  switch (unit) {
    case IREE_HAL_CAPTURE_UNIT_COUNT:
      return IREE_HAL_PROFILE_COUNTER_UNIT_COUNT;
    case IREE_HAL_CAPTURE_UNIT_CYCLES:
      return IREE_HAL_PROFILE_COUNTER_UNIT_CYCLES;
    case IREE_HAL_CAPTURE_UNIT_BYTES:
      return IREE_HAL_PROFILE_COUNTER_UNIT_BYTES;
    default:
      return IREE_HAL_PROFILE_COUNTER_UNIT_NONE;
  }
}

// Writes the counter set and its counters.
static iree_status_t iree_hal_counter_profile_describe(
    const iree_hal_counter_profile_t* profile, iree_hal_profile_sink_t* sink,
    const iree_hal_profile_chunk_metadata_t* metadata) {
  const iree_hal_capture_set_info_t* info =
      iree_hal_capture_set_info(profile->capture_set);
  iree_hal_profile_counter_set_record_t set =
      iree_hal_profile_counter_set_record_default();
  set.record_length += (uint32_t)profile->set_name.size;
  set.counter_set_id = IREE_HAL_COUNTER_PROFILE_SET_ID;
  set.physical_device_ordinal = profile->physical_device_ordinal;
  set.counter_count = (uint32_t)profile->counter_count;
  set.sample_value_count = (uint32_t)info->value_count;
  set.name_length = (uint32_t)profile->set_name.size;
  const iree_const_byte_span_t set_spans[] = {
      iree_make_const_byte_span(&set, sizeof(set)),
      iree_make_const_byte_span(profile->set_name.data, profile->set_name.size),
  };
  IREE_RETURN_IF_ERROR(iree_hal_counter_profile_write(
      sink, metadata, IREE_HAL_PROFILE_CONTENT_TYPE_COUNTER_SETS,
      IREE_ARRAYSIZE(set_spans), set_spans));

  for (iree_host_size_t i = 0; i < profile->counter_count; ++i) {
    const iree_hal_counter_profile_counter_t* counter = &profile->counters[i];
    // A counter selected by its common name also states which one was used.
    const bool renamed =
        !iree_string_view_equal(counter->name, counter->info.name);
    const iree_string_view_t native_name =
        renamed ? counter->info.name : iree_string_view_empty();
    const iree_string_view_t separator =
        renamed && !iree_string_view_is_empty(counter->info.description)
            ? IREE_SV(": ")
            : iree_string_view_empty();
    iree_hal_profile_counter_record_t record =
        iree_hal_profile_counter_record_default();
    record.flags = IREE_HAL_PROFILE_COUNTER_FLAG_RAW;
    record.unit = iree_hal_counter_profile_unit(counter->info.unit);
    record.physical_device_ordinal = profile->physical_device_ordinal;
    record.counter_set_id = IREE_HAL_COUNTER_PROFILE_SET_ID;
    record.counter_ordinal = (uint32_t)i;
    record.sample_value_offset = info->counters[i].value_offset;
    record.sample_value_count = info->counters[i].value_count;
    record.block_name_length = (uint32_t)counter->info.group.size;
    record.name_length = (uint32_t)counter->name.size;
    record.description_length = (uint32_t)(native_name.size + separator.size +
                                           counter->info.description.size);
    record.record_length += record.block_name_length + record.name_length +
                            record.description_length;
    const iree_const_byte_span_t spans[] = {
        iree_make_const_byte_span(&record, sizeof(record)),
        iree_make_const_byte_span(counter->info.group.data,
                                  counter->info.group.size),
        iree_make_const_byte_span(counter->name.data, counter->name.size),
        iree_make_const_byte_span(native_name.data, native_name.size),
        iree_make_const_byte_span(separator.data, separator.size),
        iree_make_const_byte_span(counter->info.description.data,
                                  counter->info.description.size),
    };
    IREE_RETURN_IF_ERROR(iree_hal_counter_profile_write(
        sink, metadata, IREE_HAL_PROFILE_CONTENT_TYPE_COUNTERS,
        IREE_ARRAYSIZE(spans), spans));
  }
  return iree_ok_status();
}

// Limits |snapshot| to the records before |end_position|.
static void iree_hal_counter_profile_trim_snapshot(
    uint64_t end_position, iree_host_size_t record_size,
    iree_hal_profile_event_ring_snapshot_t* snapshot) {
  const uint64_t count = end_position > snapshot->read_position
                             ? end_position - snapshot->read_position
                             : 0;
  snapshot->record_count =
      (iree_host_size_t)iree_min(count, (uint64_t)snapshot->record_count);
  iree_host_size_t remaining_length = snapshot->record_count * record_size;
  iree_host_size_t span_count = 0;
  while (remaining_length) {
    iree_const_byte_span_t* span = &snapshot->record_spans[span_count++];
    span->data_length = iree_min(span->data_length, remaining_length);
    remaining_length -= span->data_length;
  }
  snapshot->record_span_count = span_count;
}

static iree_status_t iree_hal_counter_profile_flush_samples(
    iree_hal_counter_profile_t* profile, iree_hal_profile_sink_t* sink,
    const iree_hal_profile_chunk_metadata_t* base_metadata,
    uint64_t end_position) {
  iree_hal_profile_event_ring_snapshot_t snapshot;
  iree_slim_mutex_lock(&profile->mutex);
  iree_status_t status =
      iree_hal_profile_event_ring_snapshot(&profile->samples, &snapshot);
  iree_slim_mutex_unlock(&profile->mutex);
  IREE_RETURN_IF_ERROR(status);
  iree_hal_counter_profile_trim_snapshot(
      end_position, profile->samples.record_size, &snapshot);
  if (!snapshot.record_count && !snapshot.dropped_record_count) {
    return iree_ok_status();
  }
  iree_hal_profile_chunk_metadata_t metadata = *base_metadata;
  if (snapshot.dropped_record_count) {
    metadata.flags |= IREE_HAL_PROFILE_CHUNK_FLAG_TRUNCATED;
    metadata.dropped_record_count = snapshot.dropped_record_count;
  }
  IREE_RETURN_IF_ERROR(iree_hal_counter_profile_write(
      sink, &metadata, IREE_HAL_PROFILE_CONTENT_TYPE_COUNTER_SAMPLES,
      snapshot.record_span_count,
      snapshot.record_span_count ? snapshot.record_spans : NULL));
  iree_slim_mutex_lock(&profile->mutex);
  iree_hal_profile_event_ring_commit_snapshot(&profile->samples, &snapshot);
  iree_slim_mutex_unlock(&profile->mutex);
  return iree_ok_status();
}

// Writes the collection record unless the sink already has the same one.
static iree_status_t iree_hal_counter_profile_flush_outcome(
    iree_hal_counter_profile_t* profile, iree_hal_profile_sink_t* sink,
    const iree_hal_profile_chunk_metadata_t* metadata) {
  iree_slim_mutex_lock(&profile->mutex);
  const iree_hal_counter_profile_outcome_t outcome = profile->outcome;
  iree_slim_mutex_unlock(&profile->mutex);
  const iree_hal_counter_profile_outcome_t* emitted = &profile->emitted_outcome;
  if (profile->outcome_emitted && outcome.reasons == emitted->reasons &&
      outcome.delivered_count == emitted->delivered_count &&
      outcome.skipped_count == emitted->skipped_count &&
      outcome.lost_count == emitted->lost_count &&
      outcome.contended_count == emitted->contended_count) {
    return iree_ok_status();
  }
  iree_hal_profile_collection_record_t record = profile->collection;
  record.state = outcome.skipped_count || outcome.lost_count
                     ? IREE_HAL_PROFILE_COLLECTION_STATE_PARTIAL
                     : IREE_HAL_PROFILE_COLLECTION_STATE_COMPLETE;
  record.reasons = outcome.reasons;
  record.selected_count =
      outcome.delivered_count + outcome.skipped_count + outcome.lost_count;
  record.delivered_count = outcome.delivered_count;
  record.skipped_count = outcome.skipped_count;
  record.lost_count = outcome.lost_count;
  record.contended_count = outcome.contended_count;
  const iree_const_byte_span_t spans[] = {
      iree_make_const_byte_span(&record, sizeof(record)),
      iree_make_const_byte_span(profile->message.data, profile->message.size),
  };
  IREE_RETURN_IF_ERROR(iree_hal_counter_profile_write(
      sink, metadata, IREE_HAL_PROFILE_CONTENT_TYPE_COLLECTIONS,
      profile->message.size ? 2 : 1, spans));
  profile->emitted_outcome = outcome;
  profile->outcome_emitted = true;
  return iree_ok_status();
}

iree_status_t iree_hal_counter_profile_flush(
    iree_hal_counter_profile_t* profile, iree_hal_profile_sink_t* sink,
    const iree_hal_profile_chunk_metadata_t* metadata, uint64_t end_position) {
  if (!profile->described) {
    IREE_RETURN_IF_ERROR(
        iree_hal_counter_profile_describe(profile, sink, metadata));
    profile->described = true;
  }
  IREE_RETURN_IF_ERROR(iree_hal_counter_profile_flush_samples(
      profile, sink, metadata, end_position));
  return iree_hal_counter_profile_flush_outcome(profile, sink, metadata);
}

void iree_hal_counter_profile_end(iree_hal_counter_profile_t* profile) {
  iree_hal_capture_set_release(profile->clock_set);
  profile->clock_set = NULL;
}
