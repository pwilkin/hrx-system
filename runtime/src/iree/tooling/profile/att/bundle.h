// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOOLING_PROFILE_ATT_BUNDLE_H_
#define IREE_TOOLING_PROFILE_ATT_BUNDLE_H_

#include "iree/io/file_contents.h"
#include "iree/tooling/profile/common.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

typedef struct iree_profile_att_code_object_t {
  // Profiling session owning |executable_id| and |code_object_id|.
  iree_hal_profile_session_id_t session_id;
  // Producer-local executable identifier that owns this code object.
  uint64_t executable_id;
  // Producer-local code-object marker identifier used in ATT packets.
  uint64_t code_object_id;
  // Borrowed exact HSACO bytes from the mapped profile bundle.
  iree_const_byte_span_t data;
} iree_profile_att_code_object_t;

typedef struct iree_profile_att_code_object_load_t {
  // Profiling session owning all session-local keys in this load.
  iree_hal_profile_session_id_t session_id;
  // Session-local physical device ordinal where the code object was loaded.
  uint32_t physical_device_ordinal;
  // Producer-local executable identifier that owns this code object.
  uint64_t executable_id;
  // Producer-local code-object marker identifier used in ATT packets.
  uint64_t code_object_id;
  // AMD loader delta passed to the ROCm trace decoder as load address.
  int64_t load_delta;
  // Loaded code-object memory size reported by the AMD loader.
  uint64_t load_size;
} iree_profile_att_code_object_load_t;

typedef struct iree_profile_att_function_t {
  // Profiling session owning |executable_id|.
  iree_hal_profile_session_id_t session_id;
  // Producer-local executable identifier that owns this function.
  uint64_t executable_id;
  // Function ordinal referenced by dispatch and trace records.
  uint32_t function_ordinal;
  // Borrowed function name bytes from the mapped profile bundle.
  iree_string_view_t name;
} iree_profile_att_function_t;

typedef struct iree_profile_att_dispatch_t {
  // Profiling session owning the copied dispatch identifiers.
  iree_hal_profile_session_id_t session_id;
  // Dispatch event record copied from the profile bundle.
  iree_hal_profile_dispatch_event_t record;
  // Physical device ordinal from the containing chunk metadata.
  uint32_t physical_device_ordinal;
  // Queue ordinal from the containing chunk metadata.
  uint32_t queue_ordinal;
} iree_profile_att_dispatch_t;

typedef struct iree_profile_att_trace_t {
  // Profiling session owning the copied trace identifiers.
  iree_hal_profile_session_id_t session_id;
  // Executable trace record copied from the profile bundle.
  iree_hal_profile_executable_trace_record_t record;
  // Borrowed raw ATT/SQTT trace bytes from the mapped profile bundle.
  iree_const_byte_span_t data;
} iree_profile_att_trace_t;

typedef struct iree_profile_att_profile_t {
  // Host allocator used for dynamic index arrays.
  iree_allocator_t host_allocator;
  // Mapped profile file contents retaining all borrowed record data.
  iree_io_file_contents_t* file_contents;
  // Dynamic array of embedded code-object images.
  iree_profile_att_code_object_t* code_objects;
  // Number of valid entries in |code_objects|.
  iree_host_size_t code_object_count;
  // Capacity of |code_objects| in entries.
  iree_host_size_t code_object_capacity;
  // Dynamic array of per-device code-object load records.
  iree_profile_att_code_object_load_t* code_object_loads;
  // Number of valid entries in |code_object_loads|.
  iree_host_size_t code_object_load_count;
  // Capacity of |code_object_loads| in entries.
  iree_host_size_t code_object_load_capacity;
  // Dynamic array of executable function names.
  iree_profile_att_function_t* functions;
  // Number of valid entries in |functions|.
  iree_host_size_t function_count;
  // Capacity of |functions| in entries.
  iree_host_size_t function_capacity;
  // Dynamic array of dispatch events.
  iree_profile_att_dispatch_t* dispatches;
  // Number of valid entries in |dispatches|.
  iree_host_size_t dispatch_count;
  // Capacity of |dispatches| in entries.
  iree_host_size_t dispatch_capacity;
  // Dynamic array of executable trace artifacts.
  iree_profile_att_trace_t* traces;
  // Number of valid entries in |traces|.
  iree_host_size_t trace_count;
  // Capacity of |traces| in entries.
  iree_host_size_t trace_capacity;
} iree_profile_att_profile_t;

// Initializes |out_profile| for ATT bundle indexing.
void iree_profile_att_profile_initialize(
    iree_allocator_t host_allocator, iree_profile_att_profile_t* out_profile);

// Releases dynamic arrays and any retained mapped bundle contents.
void iree_profile_att_profile_deinitialize(iree_profile_att_profile_t* profile);

// Processes one profile file record into |profile| when it carries ATT inputs.
iree_status_t iree_profile_att_profile_parse_record(
    iree_profile_att_profile_t* profile,
    const iree_hal_profile_file_record_t* record);

// Opens |path| and indexes ATT-relevant records into |profile|.
//
// Borrowed code-object, function-name, and trace payload spans remain valid
// until |profile| is deinitialized.
iree_status_t iree_profile_att_profile_parse_file(
    iree_string_view_t path, iree_profile_att_profile_t* profile);

const iree_profile_att_code_object_t* iree_profile_att_profile_find_code_object(
    const iree_profile_att_profile_t* profile,
    iree_hal_profile_session_id_t session_id, uint64_t executable_id,
    uint64_t code_object_id);

// Translates the raw device |address| of an instruction in |trace| into the
// code object loaded there and the instruction's ELF virtual address. Returns
// false if no load covers |address| or loads of different code objects do.
bool iree_profile_att_profile_resolve_address(
    const iree_profile_att_profile_t* profile,
    const iree_profile_att_trace_t* trace, uint64_t address,
    uint64_t* out_code_object_id, uint64_t* out_virtual_address);

const iree_profile_att_function_t* iree_profile_att_profile_find_function(
    const iree_profile_att_profile_t* profile,
    iree_hal_profile_session_id_t session_id, uint64_t executable_id,
    uint32_t function_ordinal);

const iree_profile_att_dispatch_t* iree_profile_att_profile_find_dispatch(
    const iree_profile_att_profile_t* profile,
    const iree_profile_att_trace_t* trace);

// Returns true if |trace| covers one execution of a whole command buffer.
bool iree_profile_att_trace_covers_command_buffer(
    const iree_profile_att_trace_t* trace);

// Returns true if |trace| covers a function whose name matches |pattern|. A
// trace of a command buffer covers the functions of its dispatch events.
bool iree_profile_att_profile_trace_covers_function(
    const iree_profile_att_profile_t* profile,
    const iree_profile_att_trace_t* trace, iree_string_view_t pattern);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_TOOLING_PROFILE_ATT_BUNDLE_H_
