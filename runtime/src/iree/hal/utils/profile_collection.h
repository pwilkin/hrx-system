// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_UTILS_PROFILE_COLLECTION_H_
#define IREE_HAL_UTILS_PROFILE_COLLECTION_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

//===----------------------------------------------------------------------===//
// iree_hal_profile_collection_t
//===----------------------------------------------------------------------===//

// What happened to the operations selected for one measurement so far.
typedef struct iree_hal_profile_collection_outcome_t {
  // Union of the reasons why operations have no data.
  iree_hal_profile_collection_reasons_t reasons;
  // Operations whose data was kept.
  uint64_t delivered_count;
  // Operations that ran unmeasured.
  uint64_t skipped_count;
  // Operations whose measurement was discarded.
  uint64_t lost_count;
  // Kept data that another user of the measuring hardware may have affected.
  uint64_t contended_count;
} iree_hal_profile_collection_outcome_t;

// Writes the collection record of one data family as its outcome develops.
// The owner serializes all access.
typedef struct iree_hal_profile_collection_t {
  // Facts fixed when the session began. State, reasons and counts are zero.
  iree_hal_profile_collection_record_t record;
  // Explanation following the record. Borrowed from the owner.
  iree_string_view_t message;
  // Whether the sink accepted |emitted_outcome|.
  bool emitted;
  // Last outcome accepted by the sink.
  iree_hal_profile_collection_outcome_t emitted_outcome;
} iree_hal_profile_collection_t;

// Prepares a collection of |data_family| on one device. |message| may be empty.
void iree_hal_profile_collection_initialize(
    iree_hal_device_profiling_data_families_t data_family,
    uint32_t physical_device_ordinal, uint64_t operation_limit,
    iree_string_view_t message, iree_hal_profile_collection_t* out_collection);

// Writes a record of |outcome| unless the sink already has the same one.
// |metadata| supplies the session identity and stream name of the chunk.
iree_status_t iree_hal_profile_collection_flush(
    iree_hal_profile_collection_t* collection,
    const iree_hal_profile_collection_outcome_t* outcome,
    iree_hal_profile_sink_t* sink,
    const iree_hal_profile_chunk_metadata_t* metadata);

// Appends to |builder| that the session runs without stable clocks because
// requesting them failed with |status|. Consumes |status|.
iree_status_t iree_hal_profile_collection_append_clock_failure(
    iree_status_t status, iree_string_builder_t* builder);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_UTILS_PROFILE_COLLECTION_H_
