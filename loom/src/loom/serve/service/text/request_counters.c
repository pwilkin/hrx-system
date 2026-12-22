// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/request_counters.h"

#include <string.h>

#include "iree/hal/slab_pool.h"

enum {
  // Most stage submissions of one epoch that can be counted.
  TEXT_COUNTER_SLOT_COUNT = 64,
};

// One stage recorded with the capture interval.
typedef struct loom_serve_text_counted_stage_t {
  // Retained identity of the bound stage this recording replaces.
  loom_runtime_stage_t source;
  // Owned recording, or NULL when recording failed.
  iree_hal_command_buffer_t* command;
} loom_serve_text_counted_stage_t;

struct loom_serve_text_request_counters_t {
  // Allocator for this record and its stage table.
  iree_allocator_t host_allocator;
  // Borrowed model whose stages are counted.
  loom_serve_text_model_t* model;
  // Host-visible backing of the results.
  iree_hal_pool_t* pool;
  // Selected counters and result storage; zero after the phase finished.
  loom_counter_capture_t capture;
  // Device epochs of the phase that the current submission issued.
  iree_host_size_t issued_epoch_count;
  // Number of slots the current submission writes.
  iree_host_size_t used_slot_count;
  // Number of entries in |stages|.
  iree_host_size_t stage_count;
  // Owned recordings indexed by model stage.
  loom_serve_text_counted_stage_t* stages;
  // Accumulated results.
  loom_serve_text_hardware_counters_t report;
};

iree_status_t loom_serve_text_counter_selection_parse(
    iree_string_view_t text,
    loom_serve_text_counter_selection_t* out_selection) {
  loom_serve_text_counter_selection_t selection = {0};
  iree_string_view_t phase;
  iree_string_view_t names;
  const bool has_names =
      iree_string_view_split(text, '=', &phase, &names) != -1;
  phase = iree_string_view_trim(phase);
  selection.prefill = iree_string_view_equal(phase, IREE_SV("prefill"));
  if (!has_names || (!selection.prefill &&
                     !iree_string_view_equal(phase, IREE_SV("decode")))) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "expected prefill=COUNTER[,COUNTER...] or decode=COUNTER[,COUNTER...]");
  }
  bool more = true;
  while (more) {
    iree_string_view_t name;
    more = iree_string_view_split(names, ',', &name, &names) != -1;
    name = iree_string_view_trim(name);
    if (iree_string_view_is_empty(name)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "counter names must not be empty");
    }
    if (selection.name_count == IREE_ARRAYSIZE(selection.names)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "at most %d counters can be selected",
                              LOOM_COUNTER_CAPTURE_MAX_COUNTERS);
    }
    selection.names[selection.name_count++] = name;
  }
  *out_selection = selection;
  return iree_ok_status();
}

static iree_status_t loom_serve_text_request_counters_create_pool(
    loom_serve_text_request_counters_t* counters) {
  const iree_hal_pool_family_access_t family = {
      .family = loom_serve_text_model_dispatch_family(counters->model),
      .usage = IREE_HAL_BUFFER_USAGE_TRANSFER,
  };
  const iree_hal_pool_scope_t scope = {
      .family_count = 1,
      .families = &family,
      .host = {.access =
                   IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE,
               .modes = IREE_HAL_MAPPING_MODE_SCOPED},
  };
  iree_hal_slab_pool_options_t options;
  iree_hal_slab_pool_options_initialize(&options);
  options.trace_name = IREE_SV("request counters");
  return iree_hal_slab_pool_create(
      loom_runtime_device_group(loom_serve_text_model_device(counters->model)),
      scope, &options, counters->host_allocator, &counters->pool);
}

iree_status_t loom_serve_text_request_counters_allocate(
    loom_serve_text_model_t* model,
    const loom_serve_text_counter_selection_t* selection,
    iree_allocator_t host_allocator,
    loom_serve_text_request_counters_t** out_counters) {
  loom_serve_text_request_counters_t* counters = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(host_allocator, sizeof(*counters),
                                             (void**)&counters));
  *counters = (loom_serve_text_request_counters_t){
      .host_allocator = host_allocator,
      .model = model,
      .report = {.prefill = selection->prefill},
  };
  iree_status_t status = loom_serve_text_request_counters_create_pool(counters);
  if (iree_status_is_ok(status)) {
    status = loom_counter_capture_initialize(
        loom_serve_text_model_dispatch_family(model), counters->pool,
        TEXT_COUNTER_SLOT_COUNT,
        (iree_string_view_list_t){selection->name_count, selection->names},
        host_allocator, &counters->capture);
  }
  if (iree_status_is_ok(status)) {
    *out_counters = counters;
  } else {
    loom_serve_text_request_counters_free(counters);
  }
  return status;
}

static void loom_serve_text_counted_stage_reset(
    loom_serve_text_counted_stage_t* stage) {
  iree_hal_command_buffer_release(stage->command);
  iree_hal_command_buffer_release(stage->source.command_buffer);
  loom_runtime_dispatch_release(stage->source.dispatch);
  *stage = (loom_serve_text_counted_stage_t){0};
}

void loom_serve_text_request_counters_finish_phase(
    loom_serve_text_request_counters_t* counters) {
  for (iree_host_size_t i = 0; i < counters->stage_count; ++i) {
    loom_serve_text_counted_stage_reset(&counters->stages[i]);
  }
  iree_allocator_free(counters->host_allocator, counters->stages);
  counters->stages = NULL;
  counters->stage_count = 0;
  loom_counter_capture_deinitialize(&counters->capture);
  iree_hal_pool_release(counters->pool);
  counters->pool = NULL;
}

void loom_serve_text_request_counters_free(
    loom_serve_text_request_counters_t* counters) {
  if (!counters) {
    return;
  }
  loom_serve_text_request_counters_finish_phase(counters);
  iree_allocator_free(counters->host_allocator, counters);
}

bool loom_serve_text_request_counters_match(
    const loom_serve_text_request_counters_t* counters, bool prefill) {
  return counters && counters->capture.set &&
         counters->report.prefill == prefill;
}

// Keeps the first cause. The request itself must not fail with its counters.
static void loom_serve_text_request_counters_note(
    loom_serve_text_request_counters_t* counters, iree_status_t status) {
  if (counters->report.failure == IREE_STATUS_OK) {
    counters->report.failure = iree_status_code(status);
  }
  iree_status_free(status);
}

// Returns the counting recording of a stage, recording it on first use and
// after another executable variant was selected.
static iree_status_t loom_serve_text_request_counters_prepare_stage(
    loom_serve_text_request_counters_t* counters, iree_host_size_t stage_index,
    const loom_runtime_stage_t* stage,
    iree_hal_command_buffer_t** out_command) {
  if (stage_index >= counters->stage_count) {
    IREE_RETURN_IF_ERROR(iree_allocator_realloc_array(
        counters->host_allocator, stage_index + 1, sizeof(*counters->stages),
        (void**)&counters->stages));
    memset(
        &counters->stages[counters->stage_count], 0,
        (stage_index + 1 - counters->stage_count) * sizeof(*counters->stages));
    counters->stage_count = stage_index + 1;
  }
  loom_serve_text_counted_stage_t* counted = &counters->stages[stage_index];
  if (!counted->command ||
      counted->source.command_buffer != stage->command_buffer ||
      counted->source.dispatch != stage->dispatch) {
    loom_serve_text_counted_stage_reset(counted);
    IREE_RETURN_IF_ERROR(loom_serve_text_model_record_captured_stage(
        counters->model, stage_index, counters->capture.set,
        &counted->command));
    counted->source = *stage;
    iree_hal_command_buffer_retain(counted->source.command_buffer);
    loom_runtime_dispatch_retain(counted->source.dispatch);
  }
  *out_command = counted->command;
  return iree_ok_status();
}

static void loom_serve_text_request_counters_select(
    void* self, iree_host_size_t stage_index, const loom_runtime_stage_t* stage,
    iree_hal_command_buffer_t** out_command,
    iree_hal_buffer_binding_t* out_result) {
  loom_serve_text_request_counters_t* counters = self;
  if (counters->used_slot_count == counters->capture.slot_count) {
    ++counters->report.skipped_submission_count;
    return;
  }
  iree_status_t status = loom_serve_text_request_counters_prepare_stage(
      counters, stage_index, stage, out_command);
  if (!iree_status_is_ok(status)) {
    ++counters->report.skipped_submission_count;
    loom_serve_text_request_counters_note(counters, status);
    return;
  }
  const iree_hal_buffer_ref_t slot = loom_counter_capture_slot(
      &counters->capture, counters->used_slot_count++);
  *out_result =
      (iree_hal_buffer_binding_t){slot.buffer, slot.offset, slot.length};
}

void loom_serve_text_request_counters_begin_submission(
    loom_serve_text_request_counters_t* counters) {
  counters->used_slot_count = 0;
  // A slot without a result must not decode as the previous epoch's.
  iree_status_t status = loom_counter_capture_reset(
      &counters->capture, counters->capture.slot_count);
  if (!iree_status_is_ok(status)) {
    loom_serve_text_request_counters_note(counters, status);
  }
  loom_serve_text_model_set_capture(
      counters->model,
      (loom_runtime_module_capture_t){
          .self = counters, .select = loom_serve_text_request_counters_select});
}

void loom_serve_text_request_counters_end_submission(
    loom_serve_text_request_counters_t* counters) {
  loom_serve_text_model_set_capture(counters->model,
                                    (loom_runtime_module_capture_t){0});
}

void loom_serve_text_request_counters_issue_epochs(
    loom_serve_text_request_counters_t* counters,
    iree_host_size_t epoch_count) {
  counters->issued_epoch_count = epoch_count;
}

void loom_serve_text_request_counters_complete_epochs(
    loom_serve_text_request_counters_t* counters, bool shared,
    bool mixed_phases) {
  counters->report.epoch_count += counters->issued_epoch_count;
  counters->report.shared_epochs |= shared;
  counters->report.mixed_phases |= mixed_phases;
  for (iree_host_size_t i = 0; i < counters->used_slot_count; ++i) {
    iree_status_t status = loom_counter_capture_collect(
        &counters->capture, i, counters->host_allocator,
        &counters->report.result);
    if (!iree_status_is_ok(status)) {
      ++counters->report.skipped_submission_count;
      loom_serve_text_request_counters_note(counters, status);
    }
  }
  counters->used_slot_count = 0;
}

void loom_serve_text_request_counters_skip_epochs(
    loom_serve_text_request_counters_t* counters, bool mixed_phases) {
  counters->report.epoch_count += counters->issued_epoch_count;
  counters->report.shared_epochs |= !mixed_phases;
  counters->report.mixed_phases |= mixed_phases;
  if (counters->report.failure == IREE_STATUS_OK) {
    counters->report.failure = mixed_phases ? IREE_STATUS_FAILED_PRECONDITION
                                            : IREE_STATUS_RESOURCE_EXHAUSTED;
  }
}

const loom_serve_text_hardware_counters_t*
loom_serve_text_request_counters_report(
    const loom_serve_text_request_counters_t* counters) {
  return counters ? &counters->report : NULL;
}
