// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/queue/pm4/capture.h"

#include "iree/hal/driver/amd/gpu/queue/pm4/commands.h"
#include "iree/hal/driver/amd/status.h"

// This program's part of a result record.
typedef struct iree_hal_amd_gpu_pm4_capture_header_t {
  // The record's own device address, written when the interval begins.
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
  // Compute flush.
  IREE_HAL_AMD_GPU_PM4_CAPTURE_JOIN_WORDS = 2,
  // Compute flush, ownership copy, ownership store and token store.
  IREE_HAL_AMD_GPU_PM4_CAPTURE_ACQUIRE_WORDS = 2 + 6 + 6 + 6,
  IREE_HAL_AMD_GPU_PM4_CAPTURE_ACQUIRE_FIXUPS = 4 * 2,
  // Ownership copy, ownership clear and signature store.
  IREE_HAL_AMD_GPU_PM4_CAPTURE_RELEASE_WORDS = 6 + 6 + 5,
  IREE_HAL_AMD_GPU_PM4_CAPTURE_RELEASE_FIXUPS = 2 * 2,
  // Ownership word of each kind.
  IREE_HAL_AMD_GPU_PM4_CAPTURE_COUNTER_OWNERSHIP_OFFSET = 0,
  IREE_HAL_AMD_GPU_PM4_CAPTURE_TRACE_OWNERSHIP_OFFSET = 64,
  // Record alignment of counters. Traces follow their layout.
  IREE_HAL_AMD_GPU_PM4_CAPTURE_COUNTER_ALIGNMENT = 16,
};

// Offset of the native state in a counter record, whose header comes first.
static uint32_t iree_hal_amd_gpu_pm4_capture_state_offset(void) {
  return sizeof(iree_hal_amd_gpu_pm4_capture_header_t);
}

// Signatures identify an equal selection across processes and are never zero.
#define IREE_HAL_AMD_GPU_PM4_CAPTURE_HASH_INITIAL UINT32_C(2166136261)
static uint32_t iree_hal_amd_gpu_pm4_capture_hash(uint32_t hash,
                                                  uint32_t value) {
  return (hash ^ value) * UINT32_C(16777619);
}

static uint32_t iree_hal_amd_gpu_pm4_capture_counter_signature(
    const amdf_gpu_counter_layout_t* layout) {
  uint32_t hash = iree_hal_amd_gpu_pm4_capture_hash(
      IREE_HAL_AMD_GPU_PM4_CAPTURE_HASH_INITIAL, layout->native_target);
  hash = iree_hal_amd_gpu_pm4_capture_hash(hash, layout->value_count);
  for (uint32_t i = 0; i < layout->counter_count; ++i) {
    hash = iree_hal_amd_gpu_pm4_capture_hash(hash, layout->counters[i].id);
    hash = iree_hal_amd_gpu_pm4_capture_hash(hash,
                                             layout->counters[i].native_event);
    hash = iree_hal_amd_gpu_pm4_capture_hash(hash,
                                             layout->counters[i].value_count);
  }
  return hash ? hash : 1;
}

static uint32_t iree_hal_amd_gpu_pm4_capture_trace_signature(
    const amdf_gpu_trace_layout_t* layout) {
  uint32_t hash = iree_hal_amd_gpu_pm4_capture_hash(
      IREE_HAL_AMD_GPU_PM4_CAPTURE_HASH_INITIAL, layout->native_target);
  hash = iree_hal_amd_gpu_pm4_capture_hash(hash, layout->token_mask);
  hash = iree_hal_amd_gpu_pm4_capture_hash(hash, layout->simd);
  hash = iree_hal_amd_gpu_pm4_capture_hash(
      hash, (uint32_t)(layout->engine_byte_length >> 12));
  for (uint32_t i = 0; i < layout->engine_count; ++i) {
    hash = iree_hal_amd_gpu_pm4_capture_hash(hash,
                                             layout->engines[i].shader_engine);
    hash = iree_hal_amd_gpu_pm4_capture_hash(
        hash, layout->engines[i].workgroup_processor);
  }
  return hash ? hash : 1;
}

// Cursor over one sequence under construction.
typedef struct iree_hal_amd_gpu_pm4_capture_builder_t {
  const iree_hal_amd_gpu_pm4_capture_program_t* program;
  // Ownership word of the program's kind.
  uint64_t ownership_address;
  uint32_t* words;
  amdf_gpu_trace_relocation_t* fixups;
  uint32_t word_count;
  uint32_t fixup_count;
} iree_hal_amd_gpu_pm4_capture_builder_t;

// Names the DWORD pair |word_offset| words ahead as an address in the record.
static void iree_hal_amd_gpu_pm4_capture_add_address(
    iree_hal_amd_gpu_pm4_capture_builder_t* builder, uint32_t word_offset,
    uint32_t result_offset) {
  for (uint32_t i = 0; i < 2; ++i) {
    builder->fixups[builder->fixup_count++] = (amdf_gpu_trace_relocation_t){
        .word_offset = builder->word_count + word_offset + i,
        .shift = 32 * i,
        .byte_offset = result_offset,
    };
  }
}

static iree_status_t iree_hal_amd_gpu_pm4_capture_add_counters(
    iree_hal_amd_gpu_pm4_capture_builder_t* builder,
    amdf_gpu_counter_sequence_t sequence, uint32_t result_offset) {
  const iree_hal_amd_gpu_pm4_capture_program_t* program = builder->program;
  const amdf_gpu_counter_sequence_info_t info =
      program->counters.sequences[sequence];
  IREE_RETURN_IF_ERROR(IREE_HAL_AMD_STATUS_FROM_AMDF(
      program->api->counter_layout_encode(&program->counters, sequence,
                                          /*address=*/0, info.word_count,
                                          builder->words + builder->word_count),
      "counter_layout_encode"));
  // The narrower native entries fit the tail of the storage they expand into:
  // entry i is read before entry 2i is written.
  amdf_gpu_trace_relocation_t* fixups = builder->fixups + builder->fixup_count;
  static_assert(sizeof(amdf_gpu_counter_relocation_t) <=
                    sizeof(amdf_gpu_trace_relocation_t),
                "native entries are expanded in place");
  amdf_gpu_counter_relocation_t* native =
      (amdf_gpu_counter_relocation_t*)(fixups + 2 * info.relocation_count) -
      info.relocation_count;
  IREE_RETURN_IF_ERROR(IREE_HAL_AMD_STATUS_FROM_AMDF(
      program->api->counter_layout_query_relocations(
          &program->counters, sequence, info.relocation_count, native),
      "counter_layout_query_relocations"));
  for (uint32_t i = 0; i < info.relocation_count; ++i) {
    amdf_gpu_counter_relocation_t relocation;
    memcpy(&relocation, &native[i], sizeof(relocation));
    iree_hal_amd_gpu_pm4_capture_add_address(
        builder, relocation.word_offset,
        result_offset + relocation.byte_offset);
  }
  builder->word_count += info.word_count;
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_gpu_pm4_capture_add_trace(
    iree_hal_amd_gpu_pm4_capture_builder_t* builder,
    amdf_gpu_trace_sequence_t sequence) {
  const iree_hal_amd_gpu_pm4_capture_program_t* program = builder->program;
  const amdf_gpu_trace_sequence_info_t info =
      program->trace.sequences[sequence];
  IREE_RETURN_IF_ERROR(IREE_HAL_AMD_STATUS_FROM_AMDF(
      program->api->trace_layout_encode(&program->trace, sequence,
                                        /*address=*/0, info.word_count,
                                        builder->words + builder->word_count),
      "trace_layout_encode"));
  amdf_gpu_trace_relocation_t* fixups = builder->fixups + builder->fixup_count;
  IREE_RETURN_IF_ERROR(IREE_HAL_AMD_STATUS_FROM_AMDF(
      program->api->trace_layout_query_relocations(
          &program->trace, sequence, info.relocation_count, fixups),
      "trace_layout_query_relocations"));
  for (uint32_t i = 0; i < info.relocation_count; ++i) {
    fixups[i].word_offset += builder->word_count;
  }
  builder->word_count += info.word_count;
  builder->fixup_count += info.relocation_count;
  return iree_ok_status();
}

static void iree_hal_amd_gpu_pm4_capture_add_copy(
    iree_hal_amd_gpu_pm4_capture_builder_t* builder, uint32_t header_field) {
  const uint32_t result_offset = builder->program->header_offset + header_field;
  iree_hal_amd_gpu_pm4_emit_copy64(builder->words + builder->word_count,
                                   builder->ownership_address, result_offset);
  iree_hal_amd_gpu_pm4_capture_add_address(builder, 4, result_offset);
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
    iree_hal_amd_gpu_pm4_capture_builder_t* builder) {
  // Earlier work must finish before this interval claims the hardware.
  iree_hal_amd_gpu_pm4_emit_compute_flush(builder->words);
  builder->word_count = 2;
  iree_hal_amd_gpu_pm4_capture_add_copy(
      builder, offsetof(iree_hal_amd_gpu_pm4_capture_header_t, previous_owner));
  // Both stores write the record's address, so the payload is a fixup as well.
  const uint32_t address[2] = {0};
  iree_hal_amd_gpu_pm4_emit_write(builder->words + builder->word_count,
                                  builder->ownership_address, 2, address);
  iree_hal_amd_gpu_pm4_capture_add_address(builder, 4, 0);
  builder->word_count += 6;
  const uint32_t token_offset =
      builder->program->header_offset +
      offsetof(iree_hal_amd_gpu_pm4_capture_header_t, token);
  iree_hal_amd_gpu_pm4_emit_write(builder->words + builder->word_count,
                                  token_offset, 2, address);
  iree_hal_amd_gpu_pm4_capture_add_address(builder, 2, token_offset);
  iree_hal_amd_gpu_pm4_capture_add_address(builder, 4, 0);
  builder->word_count += 6;
  if (builder->program->is_trace) {
    return iree_hal_amd_gpu_pm4_capture_add_trace(
        builder, AMDF_GPU_TRACE_SEQUENCE_START);
  }
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_pm4_capture_add_counters(
      builder, AMDF_GPU_COUNTER_SEQUENCE_OPEN,
      iree_hal_amd_gpu_pm4_capture_state_offset()));
  return iree_hal_amd_gpu_pm4_capture_add_counters(
      builder, AMDF_GPU_COUNTER_SEQUENCE_START, 0);
}

static iree_status_t iree_hal_amd_gpu_pm4_capture_build_sample(
    iree_hal_amd_gpu_pm4_capture_builder_t* builder) {
  return iree_hal_amd_gpu_pm4_capture_add_counters(
      builder, AMDF_GPU_COUNTER_SEQUENCE_SAMPLE, 0);
}

static iree_status_t iree_hal_amd_gpu_pm4_capture_build_close(
    iree_hal_amd_gpu_pm4_capture_builder_t* builder) {
  if (builder->program->is_trace) {
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_pm4_capture_add_trace(
        builder, AMDF_GPU_TRACE_SEQUENCE_STOP));
  } else {
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_pm4_capture_add_counters(
        builder, AMDF_GPU_COUNTER_SEQUENCE_CLOSE, 0));
  }
  iree_hal_amd_gpu_pm4_capture_add_copy(
      builder, offsetof(iree_hal_amd_gpu_pm4_capture_header_t, final_owner));
  const uint32_t free_owner[2] = {0};
  iree_hal_amd_gpu_pm4_emit_write(builder->words + builder->word_count,
                                  builder->ownership_address, 2, free_owner);
  builder->word_count += 6;
  // The last write is confirmed and with it every posted sample.
  const uint32_t signature_offset =
      builder->program->header_offset +
      offsetof(iree_hal_amd_gpu_pm4_capture_header_t, signature);
  iree_hal_amd_gpu_pm4_emit_write(builder->words + builder->word_count,
                                  signature_offset, 1,
                                  &builder->program->signature);
  iree_hal_amd_gpu_pm4_capture_add_address(builder, 2, signature_offset);
  builder->word_count += 5;
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_gpu_pm4_capture_build_end(
    iree_hal_amd_gpu_pm4_capture_builder_t* builder) {
  if (!builder->program->is_trace) {
    iree_hal_amd_gpu_pm4_emit_compute_flush(builder->words);
    builder->word_count = IREE_HAL_AMD_GPU_PM4_CAPTURE_JOIN_WORDS;
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_pm4_capture_add_counters(
        builder, AMDF_GPU_COUNTER_SEQUENCE_SAMPLE,
        builder->program->head_length));
  }
  return iree_hal_amd_gpu_pm4_capture_build_close(builder);
}

// Separately encoded sequences of a program.
enum {
  IREE_HAL_AMD_GPU_PM4_CAPTURE_BEGIN = 0,
  IREE_HAL_AMD_GPU_PM4_CAPTURE_END,
  IREE_HAL_AMD_GPU_PM4_CAPTURE_SAMPLE,
  IREE_HAL_AMD_GPU_PM4_CAPTURE_CLOSE,
  IREE_HAL_AMD_GPU_PM4_CAPTURE_SEQUENCE_COUNT,
};

// Storage of one sequence. A program without the sequence needs none.
typedef struct iree_hal_amd_gpu_pm4_capture_extent_t {
  uint32_t word_count;
  uint32_t fixup_count;
} iree_hal_amd_gpu_pm4_capture_extent_t;

// Allocates a program whose fields other than its sequences equal |params| and
// encodes the sequences.
static iree_status_t iree_hal_amd_gpu_pm4_capture_program_build(
    const iree_hal_amd_gpu_pm4_capture_program_t* params,
    const iree_hal_amd_gpu_pm4_capture_extent_t
        extents[IREE_HAL_AMD_GPU_PM4_CAPTURE_SEQUENCE_COUNT],
    uint64_t ownership_address,
    iree_hal_amd_gpu_pm4_capture_program_t** out_program) {
  uint32_t word_count = 0;
  uint32_t fixup_count = 0;
  for (uint32_t i = 0; i < IREE_HAL_AMD_GPU_PM4_CAPTURE_SEQUENCE_COUNT; ++i) {
    if (extents[i].word_count >
        IREE_HAL_AMD_GPU_PM4_CAPTURE_MAX_SEQUENCE_WORDS) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "capture selection needs %u packet words but one "
                              "interval boundary holds %u",
                              extents[i].word_count,
                              IREE_HAL_AMD_GPU_PM4_CAPTURE_MAX_SEQUENCE_WORDS);
    }
    word_count += extents[i].word_count;
    fixup_count += extents[i].fixup_count;
  }
  iree_hal_amd_gpu_pm4_capture_program_t* program = NULL;
  iree_host_size_t size = 0, fixups_offset = 0, words_offset = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      sizeof(*program), &size,
      IREE_STRUCT_FIELD(fixup_count, amdf_gpu_trace_relocation_t,
                        &fixups_offset),
      IREE_STRUCT_FIELD(word_count, uint32_t, &words_offset)));
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(params->host_allocator, size, (void**)&program));
  *program = *params;
  uint32_t* words = (void*)((uint8_t*)program + words_offset);
  amdf_gpu_trace_relocation_t* fixups =
      (void*)((uint8_t*)program + fixups_offset);
  iree_status_t (*const build[])(iree_hal_amd_gpu_pm4_capture_builder_t*) = {
      iree_hal_amd_gpu_pm4_capture_build_begin,
      iree_hal_amd_gpu_pm4_capture_build_end,
      iree_hal_amd_gpu_pm4_capture_build_sample,
      iree_hal_amd_gpu_pm4_capture_build_close,
  };
  iree_hal_amd_gpu_pm4_capture_sequence_t
      sequences[IREE_HAL_AMD_GPU_PM4_CAPTURE_SEQUENCE_COUNT] = {{0}};
  iree_status_t status = iree_ok_status();
  for (uint32_t i = 0;
       i < IREE_ARRAYSIZE(sequences) && iree_status_is_ok(status); ++i) {
    if (!extents[i].word_count) {
      continue;
    }
    iree_hal_amd_gpu_pm4_capture_builder_t builder = {
        .program = program,
        .ownership_address = ownership_address,
        .words = words,
        .fixups = fixups};
    status = build[i](&builder);
    if (iree_status_is_ok(status)) {
      IREE_ASSERT_EQ(builder.word_count, extents[i].word_count);
      IREE_ASSERT_EQ(builder.fixup_count, extents[i].fixup_count);
      sequences[i] = iree_hal_amd_gpu_pm4_capture_builder_end(&builder);
      words += extents[i].word_count;
      fixups += extents[i].fixup_count;
    }
  }
  if (iree_status_is_ok(status)) {
    program->begin = sequences[IREE_HAL_AMD_GPU_PM4_CAPTURE_BEGIN];
    program->end = sequences[IREE_HAL_AMD_GPU_PM4_CAPTURE_END];
    program->series.sample = sequences[IREE_HAL_AMD_GPU_PM4_CAPTURE_SAMPLE];
    program->series.close = sequences[IREE_HAL_AMD_GPU_PM4_CAPTURE_CLOSE];
    *out_program = program;
  } else {
    iree_hal_amd_gpu_pm4_capture_program_free(program);
  }
  return status;
}

// Returns the part of |sequence| from |first| on. No fixup may name an earlier
// word unless |first| is zero.
static iree_hal_amd_gpu_pm4_capture_sequence_t
iree_hal_amd_gpu_pm4_capture_sequence_part(
    const iree_hal_amd_gpu_pm4_capture_sequence_t* sequence, uint32_t first,
    uint32_t word_count) {
  return (iree_hal_amd_gpu_pm4_capture_sequence_t){
      .words = sequence->words + first,
      .fixups = sequence->fixups,
      .word_count = word_count,
      .fixup_count = first ? 0 : sequence->fixup_count,
      .skip_header = UINT32_C(0xc0001000) | ((word_count - 2) & 0x3fff) << 16,
  };
}

iree_status_t iree_hal_amd_gpu_pm4_capture_program_create(
    const amdf_gpu_profiling_api_t* api,
    const amdf_gpu_counter_layout_t* layout, uint64_t ownership_address,
    iree_allocator_t host_allocator,
    iree_hal_amd_gpu_pm4_capture_program_t** out_program) {
  *out_program = NULL;
  const uint32_t head_length =
      iree_hal_amd_gpu_pm4_capture_state_offset() +
      (uint32_t)iree_host_align(layout->state_byte_length,
                                IREE_HAL_AMD_GPU_PM4_CAPTURE_COUNTER_ALIGNMENT);
  const iree_hal_amd_gpu_pm4_capture_program_t params = {
      .host_allocator = host_allocator,
      .api = api,
      .counters = *layout,
      .signature = iree_hal_amd_gpu_pm4_capture_counter_signature(layout),
      .result_length = (uint32_t)iree_host_align(
          head_length + layout->sample_byte_length,
          IREE_HAL_AMD_GPU_PM4_CAPTURE_COUNTER_ALIGNMENT),
      .result_alignment = IREE_HAL_AMD_GPU_PM4_CAPTURE_COUNTER_ALIGNMENT,
      .head_length = head_length,
  };
  // Counter relocations name address pairs, which take two entries each. Only
  // OPEN and SAMPLE have any.
  const amdf_gpu_counter_sequence_info_t* sequences = layout->sequences;
  const amdf_gpu_counter_sequence_info_t open =
      sequences[AMDF_GPU_COUNTER_SEQUENCE_OPEN];
  const amdf_gpu_counter_sequence_info_t start =
      sequences[AMDF_GPU_COUNTER_SEQUENCE_START];
  const amdf_gpu_counter_sequence_info_t sample =
      sequences[AMDF_GPU_COUNTER_SEQUENCE_SAMPLE];
  const amdf_gpu_counter_sequence_info_t close =
      sequences[AMDF_GPU_COUNTER_SEQUENCE_CLOSE];
  IREE_ASSERT(!start.relocation_count && !close.relocation_count);
  const uint32_t open_words =
      IREE_HAL_AMD_GPU_PM4_CAPTURE_ACQUIRE_WORDS + open.word_count;
  const uint32_t close_words =
      close.word_count + IREE_HAL_AMD_GPU_PM4_CAPTURE_RELEASE_WORDS;
  const iree_hal_amd_gpu_pm4_capture_extent_t extents[] = {
      [IREE_HAL_AMD_GPU_PM4_CAPTURE_BEGIN] =
          {open_words + start.word_count,
           IREE_HAL_AMD_GPU_PM4_CAPTURE_ACQUIRE_FIXUPS +
               2 * open.relocation_count},
      [IREE_HAL_AMD_GPU_PM4_CAPTURE_END] =
          {IREE_HAL_AMD_GPU_PM4_CAPTURE_JOIN_WORDS + sample.word_count +
               close_words,
           2 * sample.relocation_count +
               IREE_HAL_AMD_GPU_PM4_CAPTURE_RELEASE_FIXUPS},
      [IREE_HAL_AMD_GPU_PM4_CAPTURE_SAMPLE] = {sample.word_count,
                                               2 * sample.relocation_count},
      [IREE_HAL_AMD_GPU_PM4_CAPTURE_CLOSE] =
          {close_words, IREE_HAL_AMD_GPU_PM4_CAPTURE_RELEASE_FIXUPS},
  };
  iree_hal_amd_gpu_pm4_capture_program_t* program = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_pm4_capture_program_build(
      &params, extents,
      ownership_address + IREE_HAL_AMD_GPU_PM4_CAPTURE_COUNTER_OWNERSHIP_OFFSET,
      &program));
  program->series.open = iree_hal_amd_gpu_pm4_capture_sequence_part(
      &program->begin, 0, open_words);
  program->series.start = iree_hal_amd_gpu_pm4_capture_sequence_part(
      &program->begin, open_words, start.word_count);
  *out_program = program;
  return iree_ok_status();
}

iree_status_t iree_hal_amd_gpu_pm4_capture_program_create_trace(
    const amdf_gpu_profiling_api_t* api, const amdf_gpu_trace_layout_t* layout,
    uint64_t ownership_address, iree_allocator_t host_allocator,
    iree_hal_amd_gpu_pm4_capture_program_t** out_program) {
  *out_program = NULL;
  const uint64_t result_length = layout->storage_byte_length +
                                 sizeof(iree_hal_amd_gpu_pm4_capture_header_t);
  if (result_length > UINT32_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "execution trace needs %" PRIu64
                            " bytes of storage but one result holds less than "
                            "4 GiB",
                            result_length);
  }
  const iree_hal_amd_gpu_pm4_capture_program_t params = {
      .host_allocator = host_allocator,
      .api = api,
      .is_trace = true,
      .trace = *layout,
      .signature = iree_hal_amd_gpu_pm4_capture_trace_signature(layout),
      .result_length = (uint32_t)result_length,
      .result_alignment = layout->address_alignment,
      .header_offset = (uint32_t)layout->storage_byte_length,
  };
  const amdf_gpu_trace_sequence_info_t start =
      layout->sequences[AMDF_GPU_TRACE_SEQUENCE_START];
  const amdf_gpu_trace_sequence_info_t stop =
      layout->sequences[AMDF_GPU_TRACE_SEQUENCE_STOP];
  const iree_hal_amd_gpu_pm4_capture_extent_t
      extents[IREE_HAL_AMD_GPU_PM4_CAPTURE_SEQUENCE_COUNT] = {
          [IREE_HAL_AMD_GPU_PM4_CAPTURE_BEGIN] =
              {IREE_HAL_AMD_GPU_PM4_CAPTURE_ACQUIRE_WORDS + start.word_count,
               IREE_HAL_AMD_GPU_PM4_CAPTURE_ACQUIRE_FIXUPS +
                   start.relocation_count},
          [IREE_HAL_AMD_GPU_PM4_CAPTURE_END] =
              {stop.word_count + IREE_HAL_AMD_GPU_PM4_CAPTURE_RELEASE_WORDS,
               stop.relocation_count +
                   IREE_HAL_AMD_GPU_PM4_CAPTURE_RELEASE_FIXUPS},
      };
  return iree_hal_amd_gpu_pm4_capture_program_build(
      &params, extents,
      ownership_address + IREE_HAL_AMD_GPU_PM4_CAPTURE_TRACE_OWNERSHIP_OFFSET,
      out_program);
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
    const amdf_gpu_trace_relocation_t* fixup = &sequence->fixups[i];
    words[fixup->word_offset] =
        fixup->base +
        (uint32_t)((result_address + fixup->byte_offset) >> fixup->shift);
  }
  return words + sequence->word_count;
}

void iree_hal_amd_gpu_pm4_capture_result_reset(
    const iree_hal_amd_gpu_pm4_capture_program_t* program, void* result) {
  iree_hal_amd_gpu_pm4_capture_header_t* header =
      (void*)((uint8_t*)result + program->header_offset);
  header->signature = 0;
}

// Reads the header of a record that this program completed.
static iree_status_t iree_hal_amd_gpu_pm4_capture_read_header(
    const iree_hal_amd_gpu_pm4_capture_program_t* program, const void* result,
    uint64_t* out_token, bool* out_contended) {
  iree_hal_amd_gpu_pm4_capture_header_t header;
  memcpy(&header, (const uint8_t*)result + program->header_offset,
         sizeof(header));
  if (header.signature != program->signature || !header.token) {
    return iree_make_status(
        IREE_STATUS_DATA_LOSS,
        "no completed interval of this selection wrote the capture result");
  }
  *out_token = header.token;
  *out_contended = header.previous_owner || header.final_owner != header.token;
  return iree_ok_status();
}

iree_status_t iree_hal_amd_gpu_pm4_capture_program_decode(
    const iree_hal_amd_gpu_pm4_capture_program_t* program, const void* result,
    uint64_t* out_values, bool* out_contended) {
  IREE_ASSERT(!program->is_trace);
  uint64_t token = 0;
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_pm4_capture_read_header(
      program, result, &token, out_contended));
  const amdf_gpu_counter_layout_t* layout = &program->counters;
  const uint8_t* bytes = result;
  amdf_gpu_counter_decode_flags_t flags = 0;
  IREE_RETURN_IF_ERROR(IREE_HAL_AMD_STATUS_FROM_AMDF(
      program->api->counter_layout_decode(
          layout, bytes + iree_hal_amd_gpu_pm4_capture_state_offset(),
          bytes + program->head_length, layout->value_count, out_values,
          &flags),
      "counter_layout_decode"));
  if (flags & AMDF_GPU_COUNTER_DECODE_FLAG_UNSYNCHRONIZED) {
    return iree_make_status(
        IREE_STATUS_DATA_LOSS,
        "the device had not confirmed a counter sample when it was read");
  }
  *out_contended |= (flags & AMDF_GPU_COUNTER_DECODE_FLAG_FOREIGN_STATE) != 0;
  return iree_ok_status();
}

iree_status_t iree_hal_amd_gpu_pm4_capture_program_decode_trace(
    const iree_hal_amd_gpu_pm4_capture_program_t* program, const void* result,
    amdf_gpu_trace_result_t* out_results, bool* out_contended) {
  IREE_ASSERT(program->is_trace);
  uint64_t token = 0;
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_pm4_capture_read_header(
      program, result, &token, out_contended));
  const amdf_gpu_trace_layout_t* layout = &program->trace;
  // The record starts with the native storage, so both have the same address.
  IREE_RETURN_IF_ERROR(IREE_HAL_AMD_STATUS_FROM_AMDF(
      program->api->trace_layout_decode(layout, token, result,
                                        layout->engine_count, out_results),
      "trace_layout_decode"));
  for (uint32_t i = 0; i < layout->engine_count; ++i) {
    *out_contended |=
        (out_results[i].flags & AMDF_GPU_TRACE_RESULT_FLAG_FOREIGN_STATE) != 0;
  }
  return iree_ok_status();
}
