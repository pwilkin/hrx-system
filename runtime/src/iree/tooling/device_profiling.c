// Copyright 2022 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tooling/device_profiling.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "iree/base/internal/atomics.h"
#include "iree/base/internal/math.h"
#include "iree/base/threading/mutex.h"
#include "iree/base/threading/notification.h"
#include "iree/base/threading/thread.h"
#include "iree/base/tooling/flags.h"
#include "iree/hal/utils/profile_file.h"
#include "iree/hal/utils/statistics_sink.h"
#include "iree/io/file_handle.h"

//===----------------------------------------------------------------------===//
// Profiling
//===----------------------------------------------------------------------===//

IREE_FLAG(
    string, device_profiling_mode, "",
    "HAL device profiling data families as a comma-separated list drawn from\n"
    "['queue-events', 'host-execution', 'device-queue-events',\n"
    "'dispatch-events', 'memory-events', 'device-metrics',\n"
    "'command-region-events', 'counters', 'counter-ranges',\n"
    "'executable-metadata',\n"
    "'executable-traces'] or empty to disable profiling. HAL implementations\n"
    "may require additional flags in order to configure profiling support on\n"
    "their devices. Tooling may force command buffers to retain\n"
    "metadata for modes that need command/dispatch attribution; leave this\n"
    "empty for production timing runs.");
IREE_FLAG(
    string, device_profiling_output, "",
    "Path for a raw IREE HAL profiling bundle. Required when\n"
    "--device_profiling_mode is nonempty. The output is written by tooling\n"
    "using a generic profile sink.");
IREE_FLAG(
    string, device_profiling_filter_function, "",
    "Optional glob pattern selecting executable function names that should "
    "emit\n"
    "heavy profiling artifacts such as dispatch timings or hardware counter\n"
    "samples. Cheap session metadata remains available so filtered captures\n"
    "can still be decoded.");
IREE_FLAG(
    int64_t, device_profiling_filter_command_buffer, -1,
    "Optional nonzero command buffer id selecting operations that should emit\n"
    "heavy profiling artifacts. Use iree-profile command/queue output from an\n"
    "earlier capture to find command buffer ids.");
IREE_FLAG(
    int64_t, device_profiling_filter_command_index, -1,
    "Optional zero-based command-buffer operation index selecting operations\n"
    "that should emit heavy profiling artifacts.");
IREE_FLAG(
    int64_t, device_profiling_filter_physical_device, -1,
    "Optional physical device ordinal selecting operations that should emit\n"
    "heavy profiling artifacts.");
IREE_FLAG(int64_t, device_profiling_filter_queue, -1,
          "Optional queue ordinal selecting operations that should emit heavy\n"
          "profiling artifacts.");
IREE_FLAG_LIST(
    string, device_profiling_counter,
    "Optional implementation-specific hardware counter name to capture. May "
    "be\n"
    "specified multiple times; the selected HAL driver decides which counter\n"
    "names and combinations are supported. Use "
    "--device_profiling_mode=counters\n"
    "for dispatch-scoped attribution, which may inject packets around "
    "selected\n"
    "dispatches and perturb queue timing. Use\n"
    "--device_profiling_mode=counter-ranges for low-disturbance range "
    "samples.");
IREE_FLAG(
    int64_t, device_profiling_flush_interval_ms, 0,
    "Optional interval in milliseconds for a tooling-owned background thread\n"
    "to call iree_hal_device_profiling_flush while HAL-native profiling is\n"
    "active. 0 disables periodic flushing. The selected HAL backend must\n"
    "support safe in-flight profiling snapshots for the requested data.\n"
    "Sink failures are reported when profiling ends.");
IREE_FLAG(
    int64_t, device_profiling_counter_max_samples, 0,
    "Most dispatches sampled by --device_profiling_mode=counters, or 0 for\n"
    "the device's default. Later dispatches run unsampled and the profile\n"
    "records how many. Use --device_profiling_filter_* to choose dispatches.");
IREE_FLAG(
    int64_t, device_profiling_trace_max_traces, 0,
    "Most operations traced by --device_profiling_mode=executable-traces, or\n"
    "0 for the device's default. Later operations run untraced and the\n"
    "profile records how many. Use --device_profiling_filter_* to choose\n"
    "operations.");
IREE_FLAG(
    int64_t, device_profiling_trace_buffer_size, 0,
    "Bytes reserved for each part of a trace the device records separately,\n"
    "or 0 for the device's default. A trace that does not fit is truncated\n"
    "and marked as such.");
IREE_FLAG_LIST(
    string, device_profiling_trace_selection,
    "Optional name=value choice of what --device_profiling_mode=\n"
    "executable-traces records. May be specified multiple times; the HAL\n"
    "driver defines the names and rejects unknown ones. AMD GPUs take\n"
    "shader_engine_mask, workgroup_processor and simd.");
IREE_FLAG(
    bool, device_profiling_allow_partial, false,
    "Lets each device keep the largest part of --device_profiling_mode it\n"
    "supports instead of failing when it rejects a data family. A device also\n"
    "gives up its counter families when it lacks a counter named by\n"
    "--device_profiling_counter. The profile records every family a device\n"
    "does without and the device's reason.");
IREE_FLAG(
    bool, print_device_statistics, false,
    "Enables a lightweight HAL profiling session and prints aggregate device\n"
    "statistics at shutdown. This is a command-line convenience path: it does\n"
    "not write a profiling bundle and cannot be combined with\n"
    "--device_profiling_output. When --device_profiling_mode is empty,\n"
    "tooling requests the producer's lightweight execution-statistics mode.");

struct iree_hal_profiling_from_flags_t {
  // Host allocator used for this session object.
  iree_allocator_t host_allocator;

  // Devices retained while profiling is active.
  iree_hal_device_t** devices;

  // Number of entries in |devices| and |profile_active|.
  iree_host_size_t device_count;

  // Per-device true when a nonempty HAL profiling session is active.
  bool* profile_active;

  // Periodic flush interval in milliseconds, or 0 when disabled.
  iree_duration_t flush_interval_ms;

  // Mutex serializing explicit and periodic flush calls.
  iree_slim_mutex_t flush_mutex;

  // Background flush thread owned by the session when periodic flush is active.
  iree_thread_t* flush_thread;

  // In-memory aggregate sink used by --print_device_statistics.
  iree_hal_profile_statistics_sink_t* statistics_sink;

  // Notification used to wake the flush thread during shutdown.
  iree_notification_t flush_notification;

  // Nonzero when the flush thread should stop.
  iree_atomic_int32_t flush_stop_requested;

  // Mutex protecting |flush_status|.
  iree_slim_mutex_t flush_status_mutex;

  // First background flush failure, joined with any later failures.
  iree_status_t flush_status;
};

static iree_status_t iree_hal_profile_capture_filter_set_u32_from_flag(
    int64_t flag_value, iree_hal_profile_capture_filter_flags_t flag,
    const char* flag_name, iree_hal_profile_capture_filter_t* inout_filter,
    uint32_t* out_value) {
  if (flag_value < 0) {
    return iree_ok_status();
  }
  if (flag_value > UINT32_MAX) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--%s value exceeds uint32_t", flag_name);
  }
  *out_value = (uint32_t)flag_value;
  inout_filter->flags |= flag;
  return iree_ok_status();
}

static iree_status_t iree_hal_profile_capture_filter_from_flags(
    iree_hal_profile_capture_filter_t* out_filter) {
  *out_filter = iree_hal_profile_capture_filter_default();
  if (strlen(FLAG_device_profiling_filter_function) != 0) {
    out_filter->flags |=
        IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_EXECUTABLE_FUNCTION_PATTERN;
    out_filter->executable_function_pattern =
        iree_make_cstring_view(FLAG_device_profiling_filter_function);
  }
  if (FLAG_device_profiling_filter_command_buffer == 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "--device_profiling_filter_command_buffer must be nonzero");
  } else if (FLAG_device_profiling_filter_command_buffer > 0) {
    out_filter->flags |= IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_COMMAND_BUFFER_ID;
    out_filter->command_buffer_id =
        (uint64_t)FLAG_device_profiling_filter_command_buffer;
  }
  IREE_RETURN_IF_ERROR(iree_hal_profile_capture_filter_set_u32_from_flag(
      FLAG_device_profiling_filter_command_index,
      IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_COMMAND_INDEX,
      "device_profiling_filter_command_index", out_filter,
      &out_filter->command_index));
  IREE_RETURN_IF_ERROR(iree_hal_profile_capture_filter_set_u32_from_flag(
      FLAG_device_profiling_filter_physical_device,
      IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_PHYSICAL_DEVICE_ORDINAL,
      "device_profiling_filter_physical_device", out_filter,
      &out_filter->physical_device_ordinal));
  IREE_RETURN_IF_ERROR(iree_hal_profile_capture_filter_set_u32_from_flag(
      FLAG_device_profiling_filter_queue,
      IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_QUEUE_ORDINAL,
      "device_profiling_filter_queue", out_filter, &out_filter->queue_ordinal));
  return iree_ok_status();
}

static iree_status_t iree_hal_profile_sink_create_from_flags(
    iree_allocator_t host_allocator, iree_hal_profile_sink_t** out_sink) {
  IREE_ASSERT_ARGUMENT(out_sink);
  *out_sink = NULL;

  if (strlen(FLAG_device_profiling_output) == 0) {
    return iree_ok_status();
  }

  iree_io_file_handle_t* file_handle = NULL;
  iree_status_t status = iree_io_file_handle_create(
      IREE_IO_FILE_MODE_WRITE | IREE_IO_FILE_MODE_SEQUENTIAL_SCAN |
          IREE_IO_FILE_MODE_SHARE_READ,
      iree_make_cstring_view(FLAG_device_profiling_output),
      /*initial_size=*/0, host_allocator, &file_handle);
  if (iree_status_is_ok(status)) {
    status = iree_hal_profile_file_sink_create(file_handle, host_allocator,
                                               out_sink);
  }
  iree_io_file_handle_release(file_handle);
  return status;
}

static iree_status_t iree_hal_device_profiling_data_families_from_flags(
    iree_hal_device_profiling_data_families_t* out_data_families) {
  *out_data_families = IREE_HAL_DEVICE_PROFILING_DATA_NONE;
  iree_string_view_t remaining =
      iree_string_view_trim(iree_make_cstring_view(FLAG_device_profiling_mode));
  while (remaining.size != 0) {
    iree_string_view_t family_part = iree_string_view_empty();
    iree_string_view_split(remaining, ',', &family_part, &remaining);
    family_part = iree_string_view_trim(family_part);
    if (family_part.size == 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "--device_profiling_mode contains an empty data "
                              "family");
    }
    // Accept the former name of the counter range family.
    if (iree_string_view_equal(family_part, IREE_SV("pmc-ranges"))) {
      family_part = IREE_SV("counter-ranges");
    }
    iree_hal_device_profiling_data_families_t family =
        IREE_HAL_DEVICE_PROFILING_DATA_NONE;
    for (uint32_t bit = 0; bit < 64 && !family; ++bit) {
      const iree_hal_device_profiling_data_families_t candidate = UINT64_C(1)
                                                                  << bit;
      if (iree_string_view_equal(
              family_part,
              iree_make_cstring_view(
                  iree_hal_device_profiling_data_family_name(candidate)))) {
        family = candidate;
      }
    }
    if (!family || iree_string_view_equal(family_part, IREE_SV("unknown"))) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unsupported profiling data family '%.*s'",
                              (int)family_part.size, family_part.data);
    }
    *out_data_families |= family;
    remaining = iree_string_view_trim(remaining);
  }
  return iree_ok_status();
}

iree_status_t
iree_hal_profiling_from_flags_requires_retained_command_buffer_metadata(
    bool* out_required) {
  IREE_ASSERT_ARGUMENT(out_required);
  *out_required = false;

  iree_hal_device_profiling_data_families_t data_families =
      IREE_HAL_DEVICE_PROFILING_DATA_NONE;
  IREE_RETURN_IF_ERROR(
      iree_hal_device_profiling_data_families_from_flags(&data_families));

  if (data_families == IREE_HAL_DEVICE_PROFILING_DATA_NONE) {
    *out_required = FLAG_print_device_statistics;
    return iree_ok_status();
  }

  const iree_hal_device_profiling_data_families_t command_buffer_data =
      IREE_HAL_DEVICE_PROFILING_DATA_QUEUE_EVENTS |
      IREE_HAL_DEVICE_PROFILING_DATA_HOST_EXECUTION_EVENTS |
      IREE_HAL_DEVICE_PROFILING_DATA_DEVICE_QUEUE_EVENTS |
      IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS |
      IREE_HAL_DEVICE_PROFILING_DATA_COUNTER_SAMPLES |
      IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_METADATA |
      IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_TRACES |
      IREE_HAL_DEVICE_PROFILING_DATA_COMMAND_REGION_EVENTS;
  *out_required = iree_any_bit_set(data_families, command_buffer_data);
  return iree_ok_status();
}

static bool iree_hal_device_profiling_filter_flags_present(void) {
  return strlen(FLAG_device_profiling_filter_function) != 0 ||
         FLAG_device_profiling_filter_command_buffer >= 0 ||
         FLAG_device_profiling_filter_command_index >= 0 ||
         FLAG_device_profiling_filter_physical_device >= 0 ||
         FLAG_device_profiling_filter_queue >= 0;
}

static bool iree_hal_profiling_from_flags_any_profile_active(
    const iree_hal_profiling_from_flags_t* profiling) {
  for (iree_host_size_t i = 0; i < profiling->device_count; ++i) {
    if (profiling->profile_active[i]) {
      return true;
    }
  }
  return false;
}

static bool iree_hal_profiling_from_flags_flush_should_stop(void* arg) {
  iree_hal_profiling_from_flags_t* profiling =
      (iree_hal_profiling_from_flags_t*)arg;
  return iree_atomic_load(&profiling->flush_stop_requested,
                          iree_memory_order_acquire) != 0;
}

static void iree_hal_profiling_from_flags_record_flush_status(
    iree_hal_profiling_from_flags_t* profiling, iree_status_t status) {
  if (iree_status_is_ok(status)) {
    return;
  }
  iree_slim_mutex_lock(&profiling->flush_status_mutex);
  profiling->flush_status = iree_status_join(profiling->flush_status, status);
  iree_slim_mutex_unlock(&profiling->flush_status_mutex);
}

static iree_status_t iree_hal_profiling_from_flags_consume_flush_status(
    iree_hal_profiling_from_flags_t* profiling) {
  iree_slim_mutex_lock(&profiling->flush_status_mutex);
  iree_status_t status = profiling->flush_status;
  profiling->flush_status = iree_ok_status();
  iree_slim_mutex_unlock(&profiling->flush_status_mutex);
  return status;
}

iree_status_t iree_hal_flush_profiling_from_flags(
    iree_hal_profiling_from_flags_t* profiling) {
  if (!profiling ||
      !iree_hal_profiling_from_flags_any_profile_active(profiling)) {
    return iree_ok_status();
  }
  iree_slim_mutex_lock(&profiling->flush_mutex);
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < profiling->device_count; ++i) {
    if (profiling->profile_active[i]) {
      status = iree_status_join(
          status, iree_hal_device_profiling_flush(profiling->devices[i]));
    }
  }
  iree_slim_mutex_unlock(&profiling->flush_mutex);
  return status;
}

static int iree_hal_profiling_from_flags_flush_thread_main(void* arg) {
  iree_hal_profiling_from_flags_t* profiling =
      (iree_hal_profiling_from_flags_t*)arg;

  while (!iree_hal_profiling_from_flags_flush_should_stop(profiling)) {
    const bool should_stop = iree_notification_await(
        &profiling->flush_notification,
        iree_hal_profiling_from_flags_flush_should_stop, profiling,
        iree_make_timeout_ms(profiling->flush_interval_ms));
    if (should_stop) {
      break;
    }

    iree_status_t status = iree_hal_flush_profiling_from_flags(profiling);
    if (!iree_status_is_ok(status)) {
      iree_hal_profiling_from_flags_record_flush_status(profiling, status);
      break;
    }
  }

  return 0;
}

static iree_status_t iree_hal_profiling_from_flags_start_periodic_flush(
    iree_hal_profiling_from_flags_t* profiling) {
  if (!iree_hal_profiling_from_flags_any_profile_active(profiling) ||
      profiling->flush_interval_ms == 0) {
    return iree_ok_status();
  }

  iree_notification_initialize(&profiling->flush_notification);
  iree_slim_mutex_initialize(&profiling->flush_status_mutex);
  iree_atomic_store(&profiling->flush_stop_requested, 0,
                    iree_memory_order_relaxed);

  const iree_thread_create_params_t thread_params = {
      .name = IREE_SV("iree-hal-profile-flush"),
      .priority_class = IREE_THREAD_PRIORITY_CLASS_LOW,
  };
  iree_status_t status = iree_thread_create(
      iree_hal_profiling_from_flags_flush_thread_main, profiling, thread_params,
      profiling->host_allocator, &profiling->flush_thread);
  if (!iree_status_is_ok(status)) {
    iree_slim_mutex_deinitialize(&profiling->flush_status_mutex);
    iree_notification_deinitialize(&profiling->flush_notification);
  }
  return status;
}

static iree_status_t iree_hal_profiling_from_flags_stop_periodic_flush(
    iree_hal_profiling_from_flags_t* profiling) {
  if (!profiling || !profiling->flush_thread) {
    return iree_ok_status();
  }

  iree_atomic_store(&profiling->flush_stop_requested, 1,
                    iree_memory_order_release);
  iree_notification_post(&profiling->flush_notification, IREE_ALL_WAITERS);
  // Final release joins the thread. Calling iree_thread_join before release
  // would double-join pthread-backed threads, which is undefined behavior.
  iree_thread_release(profiling->flush_thread);
  profiling->flush_thread = NULL;

  iree_status_t status =
      iree_hal_profiling_from_flags_consume_flush_status(profiling);
  iree_slim_mutex_deinitialize(&profiling->flush_status_mutex);
  iree_notification_deinitialize(&profiling->flush_notification);
  return status;
}

static void iree_hal_profiling_from_flags_release_devices(
    iree_hal_profiling_from_flags_t* profiling) {
  if (!profiling) {
    return;
  }
  for (iree_host_size_t i = 0; i < profiling->device_count; ++i) {
    iree_hal_device_release(profiling->devices[i]);
  }
  iree_allocator_free(profiling->host_allocator, profiling->profile_active);
  iree_allocator_free(profiling->host_allocator, profiling->devices);
}

// Most data families a partial session can search through. Every attempt that
// is not the last one fails before the device has done any work.
#define IREE_HAL_PROFILING_FROM_FLAGS_PARTIAL_FAMILY_CAPACITY 12

// Returns whether a device may answer |options| with |status| and still be
// profiled without some family: it does not implement one, or it has none of
// the counters the caller named. Counter names belong to one kind of device
// while the flags apply to every device.
static bool iree_hal_profiling_from_flags_is_partial_rejection(
    iree_status_t status, const iree_hal_device_profiling_options_t* options) {
  return iree_status_is_unimplemented(status) ||
         (iree_status_is_unavailable(status) && options->counter_set_count &&
          iree_hal_device_profiling_options_requests_counters(options));
}

// Begins profiling |device| with the most families of |options| it accepts and
// records the others as omissions, each with the device's reason. Consumes
// |rejection|, the device's answer to the full request.
//
// Subsets are tried in decreasing size, so the first accepted one is as large
// as any, and every request with one more family has already been rejected: its
// status is the reason for that family's omission.
static iree_status_t iree_hal_profiling_from_flags_begin_partial(
    iree_hal_device_t* device,
    const iree_hal_device_profiling_options_t* options, iree_status_t rejection,
    iree_allocator_t host_allocator, bool* out_active) {
  *out_active = false;
  iree_hal_device_profiling_data_families_t
      families[IREE_HAL_PROFILING_FROM_FLAGS_PARTIAL_FAMILY_CAPACITY];
  uint32_t family_count = 0;
  for (uint64_t remaining = options->data_families; remaining;
       remaining &= remaining - 1) {
    if (family_count == IREE_ARRAYSIZE(families)) {
      return iree_status_annotate(
          rejection, IREE_SV("too many data families for a partial session"));
    }
    families[family_count++] = remaining & (~remaining + 1);
  }
  if (!family_count) {
    return rejection;
  }

  // The device's answer to each tried subset, indexed by subset.
  const uint32_t subset_count = UINT32_C(1) << family_count;
  iree_status_t* rejections = NULL;
  iree_status_t status = iree_allocator_malloc_array(
      host_allocator, subset_count, sizeof(*rejections), (void**)&rejections);
  if (!iree_status_is_ok(status)) {
    return iree_status_join(rejection, status);
  }
  rejections[subset_count - 1] = rejection;

  bool accepted = false;
  for (uint32_t kept_count = family_count;
       kept_count-- > 0 && !accepted && iree_status_is_ok(status);) {
    for (uint32_t subset = subset_count - 1;
         subset-- > 0 && !accepted && iree_status_is_ok(status);) {
      if (iree_math_count_ones_u32(subset) != kept_count) {
        continue;
      }
      iree_hal_device_profiling_options_t partial_options = *options;
      partial_options.data_families = IREE_HAL_DEVICE_PROFILING_DATA_NONE;
      iree_hal_profile_omission_t omissions[IREE_ARRAYSIZE(families)];
      for (uint32_t i = 0; i < family_count; ++i) {
        if (subset & (UINT32_C(1) << i)) {
          partial_options.data_families |= families[i];
        } else {
          const iree_status_t reason = rejections[subset | (UINT32_C(1) << i)];
          omissions[partial_options.omission_count++] =
              (iree_hal_profile_omission_t){
                  .data_family = families[i],
                  .status_code = iree_status_code(reason),
                  .message = iree_status_message(reason),
              };
        }
      }
      partial_options.omissions = omissions;
      if (!iree_hal_device_profiling_options_requests_counters(
              &partial_options)) {
        // A selection without its family is an invalid request.
        partial_options.counter_set_count = 0;
        partial_options.counter_sets = NULL;
      }
      status = iree_hal_device_profiling_begin(device, &partial_options);
      if (iree_status_is_ok(status)) {
        accepted = true;
        *out_active = partial_options.data_families != 0;
        const iree_string_view_t device_id = iree_hal_device_id(device);
        for (iree_host_size_t i = 0; i < partial_options.omission_count; ++i) {
          fprintf(stderr, "device_profiling: %.*s omits %s: %s; %.*s\n",
                  (int)device_id.size, device_id.data,
                  iree_hal_device_profiling_data_family_name(
                      omissions[i].data_family),
                  iree_status_code_string(omissions[i].status_code),
                  (int)omissions[i].message.size, omissions[i].message.data);
        }
      } else if (iree_hal_profiling_from_flags_is_partial_rejection(
                     status, &partial_options)) {
        rejections[subset] = status;
        status = iree_ok_status();
      }
    }
  }

  for (uint32_t i = 0; i < subset_count; ++i) {
    iree_status_free(rejections[i]);
  }
  iree_allocator_free(host_allocator, rejections);
  return status;
}

// Parses the trace flags. |out_options| refers to the selections in |storage|.
static iree_status_t iree_hal_profile_trace_options_from_flags(
    iree_hal_device_profiling_data_families_t data_families,
    iree_host_size_t storage_capacity, iree_string_pair_t* storage,
    iree_hal_profile_trace_options_t* out_options) {
  *out_options = (iree_hal_profile_trace_options_t){0};
  if (FLAG_device_profiling_trace_max_traces < 0 ||
      FLAG_device_profiling_trace_buffer_size < 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--device_profiling_trace_max_traces and "
                            "--device_profiling_trace_buffer_size must be "
                            "non-negative");
  }
  const iree_flag_string_list_t selections =
      FLAG_device_profiling_trace_selection_list();
  if (!iree_any_bit_set(data_families,
                        IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_TRACES) &&
      (FLAG_device_profiling_trace_max_traces != 0 ||
       FLAG_device_profiling_trace_buffer_size != 0 || selections.count != 0)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--device_profiling_trace_* requires "
                            "--device_profiling_mode=executable-traces");
  }
  if (selections.count > storage_capacity) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "--device_profiling_trace_selection may be specified at most %" PRIhsz
        " times",
        storage_capacity);
  }
  for (iree_host_size_t i = 0; i < selections.count; ++i) {
    if (iree_string_view_split(selections.values[i], '=', &storage[i].key,
                               &storage[i].value) < 0 ||
        iree_string_view_is_empty(storage[i].key) ||
        iree_string_view_is_empty(storage[i].value)) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "--device_profiling_trace_selection expects name=value, got '%.*s'",
          (int)selections.values[i].size, selections.values[i].data);
    }
  }
  *out_options = (iree_hal_profile_trace_options_t){
      .max_trace_count = (uint64_t)FLAG_device_profiling_trace_max_traces,
      .partition_length = (uint64_t)FLAG_device_profiling_trace_buffer_size,
      .selections = {selections.count, storage},
  };
  return iree_ok_status();
}

static iree_status_t iree_hal_begin_device_list_profiling_from_flags(
    iree_host_size_t device_count, iree_hal_device_t* const* devices,
    iree_allocator_t host_allocator,
    iree_hal_profiling_from_flags_t** out_profiling) {
  IREE_ASSERT_ARGUMENT(out_profiling);
  *out_profiling = NULL;
  if (device_count == 0) {
    return iree_ok_status();
  }

  const iree_flag_string_list_t counter_names =
      FLAG_device_profiling_counter_list();
  iree_hal_device_profiling_options_t options = {0};
  IREE_RETURN_IF_ERROR(iree_hal_device_profiling_data_families_from_flags(
      &options.data_families));
  const bool statistics_requested = FLAG_print_device_statistics;
  if (statistics_requested && strlen(FLAG_device_profiling_output) != 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--print_device_statistics cannot be combined with "
                            "--device_profiling_output");
  }
  if (FLAG_device_profiling_flush_interval_ms < 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "--device_profiling_flush_interval_ms must be non-negative");
  }
  if (FLAG_device_profiling_counter_max_samples < 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "--device_profiling_counter_max_samples must be non-negative");
  }
  if (FLAG_device_profiling_counter_max_samples != 0 &&
      !iree_hal_device_profiling_options_requests_counter_samples(&options)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--device_profiling_counter_max_samples requires "
                            "--device_profiling_mode=counters");
  }
  options.counter_samples.max_sample_count =
      (uint64_t)FLAG_device_profiling_counter_max_samples;
  iree_string_pair_t trace_selections[16];
  IREE_RETURN_IF_ERROR(iree_hal_profile_trace_options_from_flags(
      options.data_families, IREE_ARRAYSIZE(trace_selections), trace_selections,
      &options.executable_traces));
  if (options.data_families == IREE_HAL_DEVICE_PROFILING_DATA_NONE) {
    if (counter_names.count != 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "--device_profiling_counter requires "
                              "--device_profiling_mode=counters or "
                              "--device_profiling_mode=counter-ranges");
    }
    if (strlen(FLAG_device_profiling_output) != 0) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "--device_profiling_output requires --device_profiling_mode");
    }
    if (iree_hal_device_profiling_filter_flags_present() &&
        !statistics_requested) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "--device_profiling_filter_* requires --device_profiling_mode or "
          "--print_device_statistics");
    }
    if (FLAG_device_profiling_flush_interval_ms != 0 && !statistics_requested) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "--device_profiling_flush_interval_ms requires "
                              "--device_profiling_mode or "
                              "--print_device_statistics");
    }
    if (statistics_requested) {
      options.flags |= IREE_HAL_DEVICE_PROFILING_FLAG_LIGHTWEIGHT_STATISTICS;
    } else {
      return iree_ok_status();
    }
  }
  if (counter_names.count != 0 &&
      !iree_any_bit_set(options.data_families,
                        IREE_HAL_DEVICE_PROFILING_DATA_COUNTER_SAMPLES |
                            IREE_HAL_DEVICE_PROFILING_DATA_COUNTER_RANGES)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "--device_profiling_counter requires --device_profiling_mode=counters "
        "or --device_profiling_mode=counter-ranges");
  }
  if (options.data_families != IREE_HAL_DEVICE_PROFILING_DATA_NONE &&
      strlen(FLAG_device_profiling_output) == 0 && !statistics_requested) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--device_profiling_mode requires "
                            "--device_profiling_output");
  }

  IREE_RETURN_IF_ERROR(
      iree_hal_profile_capture_filter_from_flags(&options.capture_filter));
  iree_hal_profile_counter_set_selection_t counter_set = {0};
  if (counter_names.count != 0) {
    counter_set.counter_name_count = counter_names.count;
    counter_set.counter_names = counter_names.values;
    options.counter_set_count = 1;
    options.counter_sets = &counter_set;
  }

  iree_hal_profiling_from_flags_t* profiling = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(host_allocator, sizeof(*profiling),
                                             (void**)&profiling));
  memset(profiling, 0, sizeof(*profiling));
  profiling->host_allocator = host_allocator;
  profiling->flush_interval_ms = FLAG_device_profiling_flush_interval_ms;
  iree_slim_mutex_initialize(&profiling->flush_mutex);

  iree_host_size_t devices_size = 0;
  iree_host_size_t active_size = 0;
  bool allocation_sizes_valid =
      iree_host_size_checked_mul(device_count, sizeof(*profiling->devices),
                                 &devices_size) &&
      iree_host_size_checked_mul(
          device_count, sizeof(*profiling->profile_active), &active_size);
  if (IREE_UNLIKELY(!allocation_sizes_valid)) {
    iree_slim_mutex_deinitialize(&profiling->flush_mutex);
    iree_allocator_free(host_allocator, profiling);
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "profiling device list is too large");
  }

  iree_status_t status = iree_allocator_malloc(host_allocator, devices_size,
                                               (void**)&profiling->devices);
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(host_allocator, active_size,
                                   (void**)&profiling->profile_active);
  }
  if (!iree_status_is_ok(status)) {
    iree_hal_profiling_from_flags_release_devices(profiling);
    iree_slim_mutex_deinitialize(&profiling->flush_mutex);
    iree_allocator_free(host_allocator, profiling);
    return status;
  }
  memset(profiling->devices, 0, devices_size);
  memset(profiling->profile_active, 0, active_size);
  profiling->device_count = device_count;
  for (iree_host_size_t i = 0; i < device_count; ++i) {
    if (!devices[i]) {
      iree_hal_profiling_from_flags_release_devices(profiling);
      iree_slim_mutex_deinitialize(&profiling->flush_mutex);
      iree_allocator_free(host_allocator, profiling);
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "profiling device list contains a null device");
    }
    profiling->devices[i] = devices[i];
    iree_hal_device_retain(profiling->devices[i]);
  }

  iree_hal_profile_sink_t* sink = NULL;
  iree_hal_profile_statistics_sink_t* statistics_sink = NULL;
  if (statistics_requested) {
    status = iree_hal_profile_statistics_sink_create(host_allocator,
                                                     &statistics_sink);
    if (iree_status_is_ok(status)) {
      sink = iree_hal_profile_statistics_sink_base(statistics_sink);
    }
  } else {
    status = iree_hal_profile_sink_create_from_flags(host_allocator, &sink);
  }
  if (iree_status_is_ok(status)) {
    options.sink = sink;
    for (iree_host_size_t i = 0; i < device_count && iree_status_is_ok(status);
         ++i) {
      status = iree_hal_device_profiling_begin(profiling->devices[i], &options);
      profiling->profile_active[i] =
          iree_status_is_ok(status) &&
          (options.data_families != IREE_HAL_DEVICE_PROFILING_DATA_NONE ||
           iree_hal_device_profiling_options_requests_lightweight_statistics(
               &options));
      if (FLAG_device_profiling_allow_partial &&
          iree_hal_profiling_from_flags_is_partial_rejection(status,
                                                             &options)) {
        status = iree_hal_profiling_from_flags_begin_partial(
            profiling->devices[i], &options, status, host_allocator,
            &profiling->profile_active[i]);
      }
    }
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_profiling_from_flags_start_periodic_flush(profiling);
  }
  if (!iree_status_is_ok(status)) {
    status = iree_status_join(
        status, iree_hal_profiling_from_flags_stop_periodic_flush(profiling));
    for (iree_host_size_t i = profiling->device_count; i > 0; --i) {
      if (profiling->profile_active[i - 1]) {
        status = iree_status_join(
            status, iree_hal_device_profiling_end(profiling->devices[i - 1]));
      }
    }
    iree_hal_profiling_from_flags_release_devices(profiling);
    iree_slim_mutex_deinitialize(&profiling->flush_mutex);
    iree_allocator_free(host_allocator, profiling);
  } else {
    profiling->statistics_sink = statistics_sink;
    statistics_sink = NULL;
    *out_profiling = profiling;
  }
  if (statistics_sink) {
    iree_hal_profile_statistics_sink_release(statistics_sink);
  } else if (!statistics_requested) {
    iree_hal_profile_sink_release(sink);
  }
  return status;
}

iree_status_t iree_hal_begin_profiling_from_flags(
    iree_hal_device_t* device, iree_allocator_t host_allocator,
    iree_hal_profiling_from_flags_t** out_profiling) {
  IREE_ASSERT_ARGUMENT(out_profiling);
  *out_profiling = NULL;
  if (!device) {
    return iree_ok_status();
  }
  return iree_hal_begin_device_list_profiling_from_flags(
      1, &device, host_allocator, out_profiling);
}

iree_status_t iree_hal_begin_device_group_profiling_from_flags(
    iree_hal_device_group_t* device_group, iree_allocator_t host_allocator,
    iree_hal_profiling_from_flags_t** out_profiling) {
  IREE_ASSERT_ARGUMENT(out_profiling);
  *out_profiling = NULL;
  if (!device_group) {
    return iree_ok_status();
  }
  iree_host_size_t device_count =
      iree_hal_device_group_device_count(device_group);
  if (device_count == 0) {
    return iree_ok_status();
  }

  iree_hal_device_t** devices = NULL;
  iree_host_size_t devices_size = 0;
  if (IREE_UNLIKELY(!iree_host_size_checked_mul(device_count, sizeof(*devices),
                                                &devices_size))) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "profiling device group is too large");
  }
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, devices_size, (void**)&devices));
  for (iree_host_size_t i = 0; i < device_count; ++i) {
    devices[i] = iree_hal_device_group_device_at(device_group, i);
  }
  iree_status_t status = iree_hal_begin_device_list_profiling_from_flags(
      device_count, devices, host_allocator, out_profiling);
  iree_allocator_free(host_allocator, devices);
  return status;
}

iree_status_t iree_hal_end_profiling_from_flags(
    iree_hal_profiling_from_flags_t* profiling) {
  if (!profiling) {
    return iree_ok_status();
  }

  iree_status_t status =
      iree_hal_profiling_from_flags_stop_periodic_flush(profiling);
  for (iree_host_size_t i = profiling->device_count; i > 0; --i) {
    if (profiling->profile_active[i - 1]) {
      status = iree_status_join(
          status, iree_hal_device_profiling_end(profiling->devices[i - 1]));
    }
  }
  if (profiling->statistics_sink) {
    status = iree_status_join(status, iree_hal_profile_statistics_sink_fprint(
                                          stderr, profiling->statistics_sink));
    iree_hal_profile_statistics_sink_release(profiling->statistics_sink);
  }
  iree_hal_profiling_from_flags_release_devices(profiling);
  iree_slim_mutex_deinitialize(&profiling->flush_mutex);
  iree_allocator_free(profiling->host_allocator, profiling);
  return status;
}
