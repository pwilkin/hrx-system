// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/queue/pm4/capture.h"

#include "iree/hal/driver/amd/gpu/queue/pm4/commands.h"
#include "iree/hal/driver/amd/status.h"

// Leading part of a result record. The state record and both samples follow at
// their computed offsets.
typedef struct iree_hal_amd_gpu_pm4_capture_header_t {
  // This record's own device address, written when the interval begins.
  uint64_t token;
  // Device ownership word before this interval took it. Zero when free.
  uint64_t previous_owner;
  // Device ownership word when this interval ended. Equals |token| unless
  // another interval took it or cleared it.
  uint64_t final_owner;
  // Program signature, written after everything else.
  uint32_t signature;
  uint32_t reserved;
} iree_hal_amd_gpu_pm4_capture_header_t;
static_assert(sizeof(iree_hal_amd_gpu_pm4_capture_header_t) == 32,
              "capture header packets write fixed offsets");

enum {
  // Largest extent one PM4 NOP can cover.
  IREE_HAL_AMD_GPU_PM4_CAPTURE_MAX_SEQUENCE_WORDS = 0x3fff + 2,
  // Compute flush, ownership copy, ownership store and token store.
  IREE_HAL_AMD_GPU_PM4_CAPTURE_ACQUIRE_WORDS = 2 + 6 + 6 + 6,
  IREE_HAL_AMD_GPU_PM4_CAPTURE_ACQUIRE_FIXUPS = 4,
  // Ownership copy, ownership clear and signature store.
  IREE_HAL_AMD_GPU_PM4_CAPTURE_RELEASE_WORDS = 6 + 6 + 5,
  IREE_HAL_AMD_GPU_PM4_CAPTURE_RELEASE_FIXUPS = 2,
};

static uint32_t iree_hal_amd_gpu_pm4_capture_state_offset(void) {
  return sizeof(iree_hal_amd_gpu_pm4_capture_header_t);
}

static uint32_t iree_hal_amd_gpu_pm4_capture_sample_offset(
    const amdf_gpu_counter_layout_t* layout, uint32_t sample) {
  return iree_hal_amd_gpu_pm4_capture_state_offset() +
         (uint32_t)iree_host_align(layout->state_byte_length, 16) +
         sample * layout->sample_byte_length;
}

// Identifies an equal selection across processes, never zero.
static uint32_t iree_hal_amd_gpu_pm4_capture_signature(
    const amdf_gpu_counter_layout_t* layout) {
  uint32_t hash = UINT32_C(2166136261);
#define IREE_HASH(value) hash = (hash ^ (uint32_t)(value)) * UINT32_C(16777619)
  IREE_HASH(layout->native_target);
  IREE_HASH(layout->value_count);
  for (uint32_t i = 0; i < layout->counter_count; ++i) {
    IREE_HASH(layout->counters[i].id);
    IREE_HASH(layout->counters[i].native_event);
    IREE_HASH(layout->counters[i].value_count);
  }
#undef IREE_HASH
  return hash ? hash : 1;
}

// Cursor over one sequence under construction.
typedef struct iree_hal_amd_gpu_pm4_capture_builder_t {
  const amdf_gpu_profiling_api_t* api;
  const amdf_gpu_counter_layout_t* layout;
  uint32_t* words;
  amdf_gpu_counter_relocation_t* fixups;
  uint32_t word_count;
  uint32_t fixup_count;
} iree_hal_amd_gpu_pm4_capture_builder_t;

static void iree_hal_amd_gpu_pm4_capture_add_fixup(
    iree_hal_amd_gpu_pm4_capture_builder_t* builder, uint32_t word_offset,
    uint32_t result_offset) {
  builder->fixups[builder->fixup_count++] = (amdf_gpu_counter_relocation_t){
      .word_offset = builder->word_count + word_offset,
      .byte_offset = result_offset,
  };
}

static iree_status_t iree_hal_amd_gpu_pm4_capture_add_native(
    iree_hal_amd_gpu_pm4_capture_builder_t* builder,
    amdf_gpu_counter_sequence_t sequence, uint32_t result_offset) {
  const amdf_gpu_counter_sequence_info_t info =
      builder->layout->sequences[sequence];
  // Encoding against the record offset leaves only the record's address to add.
  IREE_RETURN_IF_ERROR(IREE_HAL_AMD_STATUS_FROM_AMDF(
      builder->api->counter_layout_encode(builder->layout, sequence,
                                          result_offset, info.word_count,
                                          builder->words + builder->word_count),
      "counter_layout_encode"));
  amdf_gpu_counter_relocation_t* fixups =
      builder->fixups + builder->fixup_count;
  IREE_RETURN_IF_ERROR(IREE_HAL_AMD_STATUS_FROM_AMDF(
      builder->api->counter_layout_query_relocations(
          builder->layout, sequence, info.relocation_count, fixups),
      "counter_layout_query_relocations"));
  for (uint32_t i = 0; i < info.relocation_count; ++i) {
    fixups[i].word_offset += builder->word_count;
    fixups[i].byte_offset += result_offset;
  }
  builder->word_count += info.word_count;
  builder->fixup_count += info.relocation_count;
  return iree_ok_status();
}

static void iree_hal_amd_gpu_pm4_capture_add_copy(
    iree_hal_amd_gpu_pm4_capture_builder_t* builder, uint64_t source_address,
    uint32_t result_offset) {
  iree_hal_amd_gpu_pm4_emit_copy64(builder->words + builder->word_count,
                                   source_address, result_offset);
  iree_hal_amd_gpu_pm4_capture_add_fixup(builder, 4, result_offset);
  builder->word_count += 6;
}

static iree_hal_amd_gpu_pm4_capture_sequence_t
iree_hal_amd_gpu_pm4_capture_builder_end(
    const iree_hal_amd_gpu_pm4_capture_builder_t* builder) {
  return (iree_hal_amd_gpu_pm4_capture_sequence_t){
      .words = builder->words,
      .fixups = builder->fixups,
      .word_count = builder->word_count,
      .fixup_count = builder->fixup_count,
      .skip_header = UINT32_C(0xc0001000) | ((builder->word_count - 2) & 0x3fff)
                                                << 16,
  };
}

static iree_status_t iree_hal_amd_gpu_pm4_capture_build_begin(
    iree_hal_amd_gpu_pm4_capture_builder_t* builder,
    uint64_t ownership_address) {
  // Earlier work must finish before this interval claims the counters.
  iree_hal_amd_gpu_pm4_emit_compute_flush(builder->words);
  builder->word_count = 2;
  iree_hal_amd_gpu_pm4_capture_add_copy(
      builder, ownership_address,
      offsetof(iree_hal_amd_gpu_pm4_capture_header_t, previous_owner));
  // Both stores write the record's address, so the payload is a fixup as well.
  const uint32_t address[2] = {0};
  iree_hal_amd_gpu_pm4_emit_write(builder->words + builder->word_count,
                                  ownership_address, 2, address);
  iree_hal_amd_gpu_pm4_capture_add_fixup(builder, 4, 0);
  builder->word_count += 6;
  iree_hal_amd_gpu_pm4_emit_write(
      builder->words + builder->word_count,
      offsetof(iree_hal_amd_gpu_pm4_capture_header_t, token), 2, address);
  iree_hal_amd_gpu_pm4_capture_add_fixup(
      builder, 2, offsetof(iree_hal_amd_gpu_pm4_capture_header_t, token));
  iree_hal_amd_gpu_pm4_capture_add_fixup(builder, 4, 0);
  builder->word_count += 6;
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_pm4_capture_add_native(
      builder, AMDF_GPU_COUNTER_SEQUENCE_START,
      iree_hal_amd_gpu_pm4_capture_state_offset()));
  return iree_hal_amd_gpu_pm4_capture_add_native(
      builder, AMDF_GPU_COUNTER_SEQUENCE_SAMPLE_BEGIN,
      iree_hal_amd_gpu_pm4_capture_sample_offset(builder->layout, 0));
}

static iree_status_t iree_hal_amd_gpu_pm4_capture_build_end(
    iree_hal_amd_gpu_pm4_capture_builder_t* builder, uint64_t ownership_address,
    uint32_t signature) {
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_pm4_capture_add_native(
      builder, AMDF_GPU_COUNTER_SEQUENCE_SAMPLE_END,
      iree_hal_amd_gpu_pm4_capture_sample_offset(builder->layout, 1)));
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_pm4_capture_add_native(
      builder, AMDF_GPU_COUNTER_SEQUENCE_STOP, 0));
  iree_hal_amd_gpu_pm4_capture_add_copy(
      builder, ownership_address,
      offsetof(iree_hal_amd_gpu_pm4_capture_header_t, final_owner));
  const uint32_t free_owner[2] = {0};
  iree_hal_amd_gpu_pm4_emit_write(builder->words + builder->word_count,
                                  ownership_address, 2, free_owner);
  builder->word_count += 6;
  const uint32_t signature_offset =
      offsetof(iree_hal_amd_gpu_pm4_capture_header_t, signature);
  iree_hal_amd_gpu_pm4_emit_write(builder->words + builder->word_count,
                                  signature_offset, 1, &signature);
  iree_hal_amd_gpu_pm4_capture_add_fixup(builder, 2, signature_offset);
  builder->word_count += 5;
  return iree_ok_status();
}

iree_status_t iree_hal_amd_gpu_pm4_capture_program_create(
    const amdf_gpu_profiling_api_t* api,
    const amdf_gpu_counter_layout_t* layout, uint64_t ownership_address,
    iree_allocator_t host_allocator,
    iree_hal_amd_gpu_pm4_capture_program_t** out_program) {
  *out_program = NULL;
  const amdf_gpu_counter_sequence_info_t* sequences = layout->sequences;
  const uint32_t begin_words =
      IREE_HAL_AMD_GPU_PM4_CAPTURE_ACQUIRE_WORDS +
      sequences[AMDF_GPU_COUNTER_SEQUENCE_START].word_count +
      sequences[AMDF_GPU_COUNTER_SEQUENCE_SAMPLE_BEGIN].word_count;
  const uint32_t end_words =
      IREE_HAL_AMD_GPU_PM4_CAPTURE_RELEASE_WORDS +
      sequences[AMDF_GPU_COUNTER_SEQUENCE_SAMPLE_END].word_count +
      sequences[AMDF_GPU_COUNTER_SEQUENCE_STOP].word_count;
  const uint32_t begin_fixups =
      IREE_HAL_AMD_GPU_PM4_CAPTURE_ACQUIRE_FIXUPS +
      sequences[AMDF_GPU_COUNTER_SEQUENCE_START].relocation_count +
      sequences[AMDF_GPU_COUNTER_SEQUENCE_SAMPLE_BEGIN].relocation_count;
  const uint32_t end_fixups =
      IREE_HAL_AMD_GPU_PM4_CAPTURE_RELEASE_FIXUPS +
      sequences[AMDF_GPU_COUNTER_SEQUENCE_SAMPLE_END].relocation_count +
      sequences[AMDF_GPU_COUNTER_SEQUENCE_STOP].relocation_count;
  if (iree_max(begin_words, end_words) >
      IREE_HAL_AMD_GPU_PM4_CAPTURE_MAX_SEQUENCE_WORDS) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "counter selection needs %u packet words but one "
                            "interval boundary holds %u",
                            iree_max(begin_words, end_words),
                            IREE_HAL_AMD_GPU_PM4_CAPTURE_MAX_SEQUENCE_WORDS);
  }
  iree_hal_amd_gpu_pm4_capture_program_t* program = NULL;
  iree_host_size_t size = 0, fixups_offset = 0, words_offset = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      sizeof(*program), &size,
      IREE_STRUCT_FIELD(begin_fixups + end_fixups,
                        amdf_gpu_counter_relocation_t, &fixups_offset),
      IREE_STRUCT_FIELD(begin_words + end_words, uint32_t, &words_offset)));
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, size, (void**)&program));
  program->host_allocator = host_allocator;
  program->api = api;
  program->layout = *layout;
  program->signature = iree_hal_amd_gpu_pm4_capture_signature(layout);
  program->result_length = (uint32_t)iree_host_align(
      iree_hal_amd_gpu_pm4_capture_sample_offset(layout, 2),
      IREE_HAL_AMD_GPU_PM4_CAPTURE_RESULT_ALIGNMENT);
  uint32_t* words = (void*)((uint8_t*)program + words_offset);
  amdf_gpu_counter_relocation_t* fixups =
      (void*)((uint8_t*)program + fixups_offset);
  iree_hal_amd_gpu_pm4_capture_builder_t begin = {
      .api = api, .layout = layout, .words = words, .fixups = fixups};
  iree_hal_amd_gpu_pm4_capture_builder_t end = {
      .api = api,
      .layout = layout,
      .words = words + begin_words,
      .fixups = fixups + begin_fixups};
  iree_status_t status =
      iree_hal_amd_gpu_pm4_capture_build_begin(&begin, ownership_address);
  if (iree_status_is_ok(status)) {
    status = iree_hal_amd_gpu_pm4_capture_build_end(&end, ownership_address,
                                                    program->signature);
  }
  if (iree_status_is_ok(status)) {
    IREE_ASSERT_EQ(begin.word_count, begin_words);
    IREE_ASSERT_EQ(begin.fixup_count, begin_fixups);
    IREE_ASSERT_EQ(end.word_count, end_words);
    IREE_ASSERT_EQ(end.fixup_count, end_fixups);
    program->begin = iree_hal_amd_gpu_pm4_capture_builder_end(&begin);
    program->end = iree_hal_amd_gpu_pm4_capture_builder_end(&end);
    *out_program = program;
  } else {
    iree_allocator_free(host_allocator, program);
  }
  return status;
}

void iree_hal_amd_gpu_pm4_capture_program_free(
    iree_hal_amd_gpu_pm4_capture_program_t* program) {
  if (program) {
    iree_allocator_free(program->host_allocator, program);
  }
}

uint32_t* iree_hal_amd_gpu_pm4_capture_sequence_emit(
    const iree_hal_amd_gpu_pm4_capture_sequence_t* sequence,
    uint64_t result_address, uint32_t* words) {
  memcpy(words, sequence->words, sequence->word_count * sizeof(*words));
  for (uint32_t i = 0; i < sequence->fixup_count; ++i) {
    const uint64_t address = result_address + sequence->fixups[i].byte_offset;
    words[sequence->fixups[i].word_offset] = (uint32_t)address;
    words[sequence->fixups[i].word_offset + 1] = (uint32_t)(address >> 32);
  }
  return words + sequence->word_count;
}

void iree_hal_amd_gpu_pm4_capture_result_reset(void* result) {
  ((iree_hal_amd_gpu_pm4_capture_header_t*)result)->signature = 0;
}

iree_status_t iree_hal_amd_gpu_pm4_capture_program_decode(
    const iree_hal_amd_gpu_pm4_capture_program_t* program, const void* result,
    uint64_t* out_values, bool* out_contended) {
  const uint8_t* bytes = result;
  iree_hal_amd_gpu_pm4_capture_header_t header;
  memcpy(&header, bytes, sizeof(header));
  if (header.signature != program->signature || !header.token) {
    return iree_make_status(
        IREE_STATUS_DATA_LOSS,
        "no completed interval of this selection wrote the capture result");
  }
  amdf_gpu_counter_decode_flags_t flags = 0;
  IREE_RETURN_IF_ERROR(IREE_HAL_AMD_STATUS_FROM_AMDF(
      program->api->counter_layout_decode(
          &program->layout, bytes + iree_hal_amd_gpu_pm4_capture_state_offset(),
          bytes +
              iree_hal_amd_gpu_pm4_capture_sample_offset(&program->layout, 0),
          bytes +
              iree_hal_amd_gpu_pm4_capture_sample_offset(&program->layout, 1),
          program->layout.value_count, out_values, &flags),
      "counter_layout_decode"));
  if (flags & AMDF_GPU_COUNTER_DECODE_FLAG_UNSYNCHRONIZED) {
    return iree_make_status(
        IREE_STATUS_DATA_LOSS,
        "the device had not confirmed a counter sample when it was read");
  }
  *out_contended = header.previous_owner ||
                   header.final_owner != header.token ||
                   (flags & AMDF_GPU_COUNTER_DECODE_FLAG_FOREIGN_STATE);
  return iree_ok_status();
}
