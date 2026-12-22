// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/utils/profile_collection.h"

void iree_hal_profile_collection_initialize(
    iree_hal_device_profiling_data_families_t data_family,
    uint32_t physical_device_ordinal, uint64_t operation_limit,
    iree_string_view_t message, iree_hal_profile_collection_t* out_collection) {
  *out_collection = (iree_hal_profile_collection_t){
      .record = iree_hal_profile_collection_record_default(),
      .message = message,
  };
  iree_hal_profile_collection_record_t* record = &out_collection->record;
  record->record_length += (uint32_t)message.size;
  record->message_length = (uint32_t)message.size;
  record->data_family = data_family;
  record->physical_device_ordinal = physical_device_ordinal;
  record->operation_limit = operation_limit;
}

static bool iree_hal_profile_collection_outcome_equal(
    const iree_hal_profile_collection_outcome_t* lhs,
    const iree_hal_profile_collection_outcome_t* rhs) {
  return lhs->reasons == rhs->reasons &&
         lhs->delivered_count == rhs->delivered_count &&
         lhs->skipped_count == rhs->skipped_count &&
         lhs->lost_count == rhs->lost_count &&
         lhs->contended_count == rhs->contended_count;
}

iree_status_t iree_hal_profile_collection_flush(
    iree_hal_profile_collection_t* collection,
    const iree_hal_profile_collection_outcome_t* outcome,
    iree_hal_profile_sink_t* sink,
    const iree_hal_profile_chunk_metadata_t* base_metadata) {
  if (collection->emitted && iree_hal_profile_collection_outcome_equal(
                                 &collection->emitted_outcome, outcome)) {
    return iree_ok_status();
  }
  iree_hal_profile_collection_record_t record = collection->record;
  record.state = outcome->skipped_count || outcome->lost_count
                     ? IREE_HAL_PROFILE_COLLECTION_STATE_PARTIAL
                     : IREE_HAL_PROFILE_COLLECTION_STATE_COMPLETE;
  record.reasons = outcome->reasons;
  record.selected_count =
      outcome->delivered_count + outcome->skipped_count + outcome->lost_count;
  record.delivered_count = outcome->delivered_count;
  record.skipped_count = outcome->skipped_count;
  record.lost_count = outcome->lost_count;
  record.contended_count = outcome->contended_count;
  const iree_const_byte_span_t spans[] = {
      iree_make_const_byte_span(&record, sizeof(record)),
      iree_make_const_byte_span(collection->message.data,
                                collection->message.size),
  };
  iree_hal_profile_chunk_metadata_t metadata = *base_metadata;
  metadata.content_type = IREE_HAL_PROFILE_CONTENT_TYPE_COLLECTIONS;
  IREE_RETURN_IF_ERROR(iree_hal_profile_sink_write(
      sink, &metadata, collection->message.size ? 2 : 1, spans));
  collection->emitted_outcome = *outcome;
  collection->emitted = true;
  return iree_ok_status();
}

iree_status_t iree_hal_profile_collection_append_clock_failure(
    iree_status_t status, iree_string_builder_t* builder) {
  const iree_string_view_t reason = iree_status_message(status);
  iree_status_t append_status = iree_string_builder_append_format(
      builder, "%sclocks were not held stable: %s; %.*s",
      iree_string_builder_size(builder) ? "; " : "",
      iree_status_code_string(iree_status_code(status)), (int)reason.size,
      reason.data);
  iree_status_free(status);
  return append_status;
}
