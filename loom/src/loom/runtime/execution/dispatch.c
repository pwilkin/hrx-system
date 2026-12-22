// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/execution/dispatch.h"

struct loom_runtime_dispatch_t {
  // Shared ownership between native cache entries and retained model modules.
  iree_atomic_ref_count_t ref_count;
  // Allocator owning this descriptor and its trailing argument map.
  iree_allocator_t host_allocator;
  // Retained native executable loaded for the model's exact queue family.
  iree_hal_executable_t* executable;
  // Executable-local entry resolved at preparation.
  iree_hal_executable_function_t function;
  // Concrete launch geometry produced by the matching compiler invocation.
  iree_hal_dispatch_config_t config;
  // Number of logical buffer arguments and native binding slots.
  uint16_t binding_count;
  // Native binding ordinal for each logical argument.
  uint16_t bindings[];
};

void loom_runtime_dispatch_retain(loom_runtime_dispatch_t* dispatch) {
  if (dispatch) {
    iree_atomic_ref_count_inc(&dispatch->ref_count);
  }
}

void loom_runtime_dispatch_release(loom_runtime_dispatch_t* dispatch) {
  if (dispatch && iree_atomic_ref_count_dec(&dispatch->ref_count) == 1) {
    iree_hal_executable_release(dispatch->executable);
    iree_allocator_free(dispatch->host_allocator, dispatch);
  }
}

bool loom_runtime_dispatch_is_shared(const loom_runtime_dispatch_t* dispatch) {
  return iree_atomic_ref_count_load(&dispatch->ref_count) != 1;
}

iree_status_t loom_runtime_dispatch_create(
    iree_hal_executable_t* executable, iree_hal_executable_function_t function,
    iree_hal_dispatch_config_t config, iree_allocator_t host_allocator,
    loom_runtime_dispatch_t** out_dispatch) {
  *out_dispatch = NULL;
  iree_hal_executable_function_info_t info;
  IREE_RETURN_IF_ERROR(
      iree_hal_executable_function_info(executable, function, &info));
  if (info.constant_byte_length || info.parameter_count != info.binding_count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "direct stage requires a buffer-only signature");
  }
  loom_runtime_dispatch_t* dispatch = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_struct_array(
      host_allocator, sizeof(*dispatch), info.binding_count,
      sizeof(*dispatch->bindings), (void**)&dispatch));
  iree_atomic_ref_count_init(&dispatch->ref_count);
  dispatch->host_allocator = host_allocator;
  dispatch->executable = executable;
  iree_hal_executable_retain(executable);
  dispatch->function = function;
  dispatch->config = config;
  dispatch->binding_count = info.binding_count;
  iree_hal_executable_function_parameter_t* parameters = NULL;
  iree_status_t status = iree_ok_status();
  if (info.parameter_count) {
    status =
        iree_allocator_malloc_array(host_allocator, info.parameter_count,
                                    sizeof(*parameters), (void**)&parameters);
    if (iree_status_is_ok(status)) {
      status = iree_hal_executable_function_parameters(
          executable, function, info.parameter_count, parameters);
    }
  }
  for (uint16_t i = 0; i < info.parameter_count && iree_status_is_ok(status);
       ++i) {
    if (parameters[i].type !=
        IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_BINDING) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "direct stage argument %u is not a buffer", i);
    } else {
      dispatch->bindings[i] = parameters[i].offset;
    }
  }
  iree_allocator_free(host_allocator, parameters);
  if (iree_status_is_ok(status)) {
    *out_dispatch = dispatch;
  } else {
    loom_runtime_dispatch_release(dispatch);
  }
  return status;
}

uint16_t loom_runtime_dispatch_binding_count(
    const loom_runtime_dispatch_t* dispatch) {
  return dispatch->binding_count;
}

iree_status_t loom_runtime_dispatch_issue(
    const loom_runtime_dispatch_t* dispatch,
    loom_runtime_execution_t* execution,
    iree_hal_buffer_binding_table_t bindings, iree_hal_buffer_ref_t* scratch,
    uint64_t* out_value) {
  for (uint16_t i = 0; i < dispatch->binding_count; ++i) {
    const iree_hal_buffer_binding_t* binding = &bindings.bindings[i];
    scratch[dispatch->bindings[i]] = iree_hal_make_buffer_ref(
        binding->buffer, binding->offset, binding->length);
  }
  return loom_runtime_execution_dispatch(
      execution, dispatch->executable, dispatch->function, dispatch->config,
      (iree_hal_buffer_ref_list_t){dispatch->binding_count, scratch},
      out_value);
}

iree_status_t loom_runtime_dispatch_record_captured(
    const loom_runtime_dispatch_t* dispatch,
    const iree_hal_queue_family_t* queue_family,
    iree_hal_command_buffer_mode_t mode, iree_hal_capture_set_t* capture_set,
    iree_hal_command_buffer_t** out_command) {
  iree_hal_buffer_ref_t* bindings = NULL;
  if (dispatch->binding_count) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
        dispatch->host_allocator, dispatch->binding_count, sizeof(*bindings),
        (void**)&bindings));
  }
  for (uint16_t i = 0; i < dispatch->binding_count; ++i) {
    bindings[dispatch->bindings[i]] = iree_hal_make_indirect_buffer_ref(
        /*buffer_slot=*/i, /*offset=*/0, IREE_HAL_WHOLE_BUFFER);
  }
  iree_hal_command_buffer_t* command = NULL;
  iree_status_t status = iree_hal_command_buffer_create(
      queue_family, mode, IREE_HAL_COMMAND_CATEGORY_DISPATCH,
      dispatch->binding_count + 1, &command);
  if (iree_status_is_ok(status)) {
    status = iree_hal_command_buffer_begin(command);
  }
  if (iree_status_is_ok(status)) {
    const iree_hal_barrier_t acquire = {
        .source_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_ISSUE,
        .target_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
        .flags = IREE_HAL_BARRIER_FLAG_ACQUIRE_SYSTEM_SCOPE,
    };
    status = iree_hal_command_buffer_barrier(command, &acquire);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_command_buffer_begin_capture(
        command, capture_set,
        iree_hal_make_indirect_buffer_ref(
            dispatch->binding_count, /*offset=*/0,
            iree_hal_capture_set_info(capture_set)->result_length),
        IREE_HAL_CAPTURE_FLAG_NONE);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_command_buffer_dispatch(
        command, dispatch->executable, dispatch->function, dispatch->config,
        iree_const_byte_span_empty(),
        (iree_hal_buffer_ref_list_t){dispatch->binding_count, bindings},
        IREE_HAL_DISPATCH_FLAG_NONE);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_command_buffer_end_capture(command);
  }
  if (iree_status_is_ok(status)) {
    const iree_hal_barrier_t release = {
        .source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
        .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
        .flags = IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
    };
    status = iree_hal_command_buffer_barrier(command, &release);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_command_buffer_end(command);
  }
  iree_allocator_free(dispatch->host_allocator, bindings);
  if (iree_status_is_ok(status)) {
    *out_command = command;
  } else {
    iree_hal_command_buffer_release(command);
  }
  return status;
}
