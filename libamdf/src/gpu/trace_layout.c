// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/gpu/trace_layout.h"

#include <stddef.h>
#include <string.h>

#include "libamdf/src/gpu/profiling_packets.h"

// Outcome of one engine at the start of the storage. START writes `control` and
// STOP the other fields.
typedef struct amdf_gpu_trace_record_t {
  // Write pointer in 32-byte units.
  uint32_t write_pointer;
  // Trace status after the trace stopped.
  uint32_t status;
  // Tokens the hardware dropped.
  uint32_t dropped_count;
  // Trace control another collector may have left.
  uint32_t control;
} amdf_gpu_trace_record_t;

enum {
  // The records of all engines occupy the first page of the storage.
  AMDF_GPU_TRACE_RECORDS_BYTE_LENGTH = 4096,
  AMDF_GPU_TRACE_ADDRESS_ALIGNMENT = 4096,
  AMDF_GPU_TRACE_SIMD_COUNT = 4,

  // COMPUTE_THREAD_TRACE_ENABLE.
  AMDF_GPU_TRACE_COMPUTE_ENABLE = 0xb878,
  // SQ_THREAD_TRACE_CTRL. A nonzero MODE field means tracing is on.
  AMDF_GPU_TRACE_CONTROL = 0x367b0,
  AMDF_GPU_TRACE_CONTROL_MODE_MASK = 0x3,
  // SQ_THREAD_TRACE_MASK: PS, GS, HS and CS wave types, with the workgroup
  // processor above bit 4 and the SIMD below.
  AMDF_GPU_TRACE_MASK = 0x367b4,
  AMDF_GPU_TRACE_MASK_WAVE_TYPES = 0x55 << 10,
  // SQ_THREAD_TRACE_TOKEN_MASK.
  AMDF_GPU_TRACE_TOKEN_MASK = 0x367b8,
  // SQ_THREAD_TRACE_WPTR, whose offset field has 29 bits.
  AMDF_GPU_TRACE_WRITE_POINTER = 0x367bc,
  AMDF_GPU_TRACE_WRITE_POINTER_MASK = 0x1fffffff,
  // SQ_THREAD_TRACE_STATUS and its FINISH_DONE, WRITE_ERROR and BUSY fields.
  AMDF_GPU_TRACE_STATUS = 0x367d0,
  AMDF_GPU_TRACE_STATUS_FINISH_DONE_MASK = 0x00fff000,
  AMDF_GPU_TRACE_STATUS_WRITE_ERROR_MASK = 0x01000000,
  AMDF_GPU_TRACE_STATUS_BUSY_MASK = 0x02000000,
  // SQ_THREAD_TRACE_DROPPED_CNTR.
  AMDF_GPU_TRACE_DROPPED_COUNT = 0x367e8,

  // Relocations of a memory address and of a buffer's page number.
  AMDF_GPU_TRACE_ADDRESS_RELOCATIONS = 2,
};
// GRBM_GFX_INDEX of shader array zero in one engine, all instances.
#define AMDF_GPU_TRACE_ENGINE_INDEX(engine) \
  (((engine) << 16) | (UINT32_C(1) << 30))

// Register addresses and control values that differ between generations.
typedef struct amdf_gpu_trace_generation_t {
  // GFX IP major and minor version of the row.
  uint32_t major;
  uint32_t minor;
  // Steppings on which these sequences ran and a decoder accepted the trace.
  uint32_t verified_steppings;
  // Register enabling the SQG events and its two values. Without the events the
  // finish event never completes. The idle value is the reset default.
  uint32_t event_control;
  uint32_t event_control_tracing;
  uint32_t event_control_idle;
  // SQ_THREAD_TRACE_BUF0_BASE in 4 KiB units.
  uint32_t buffer_base;
  // SQ_THREAD_TRACE_BUF0_BASE_HI, or zero when the size register carries the
  // high base bits. The write pointer then resets with the buffer.
  uint32_t buffer_base_high;
  // SQ_THREAD_TRACE_BUF0_SIZE and the first bit of its 4 KiB unit count.
  uint32_t buffer_size;
  uint32_t buffer_size_shift;
  // SQ_THREAD_TRACE_CTRL with tracing on and off.
  uint32_t control_tracing;
  uint32_t control_idle;
  // Tokens the ROCm trace decoder can read.
  uint32_t token_mask;
  // The write pointer counts from the buffer's address instead of zero.
  bool write_pointer_includes_base;
} amdf_gpu_trace_generation_t;

// The values of rows without another source come from Mesa (ac_sqtt.c and its
// register databases) and aqlprofile.
//
// GFX9 needs another sequence without a finish event. GFX10 has these registers
// in privileged space. The references disagree on the GFX11.7 write pointer,
// and GFX12.5 has its own register set. None of them has a row.
static const amdf_gpu_trace_generation_t amdf_gpu_trace_generations[] = {
    // These values produced decodable traces on gfx1151 in sequences that did
    // not read the trace control first. The sequences here have not run there.
    {
        .major = 11,
        .minor = 5,
        .verified_steppings = 0,
        // SPI_CONFIG_CNTL: SQG top and bottom events over the reset default.
        .event_control = 0x31100,
        .event_control_tracing = UINT32_C(0xc362c688),
        .event_control_idle = UINT32_C(0xc062c688),
        .buffer_base = 0x367a0,
        .buffer_size = 0x367a4,
        .buffer_size_shift = 8,
        // Draw events, 4096-clock realtime tokens, utilization timer, high
        // water 5/8. SQ and SPI stall instead of losing tokens or registers.
        .control_tracing = UINT32_C(0x80023d41),
        .control_idle = UINT32_C(0x80023d40),
        // All register tokens. No VMEM or ALU execution, event, utilization or
        // wave-allocation tokens and no bottom-of-pipe events.
        .token_mask = UINT32_C(0x003f0683),
        .write_pointer_includes_base = false,
    },
    {
        .major = 11,
        .minor = 0,
        .verified_steppings = 0,
        .event_control = 0x31100,
        .event_control_tracing = UINT32_C(0xc362c688),
        .event_control_idle = UINT32_C(0xc062c688),
        .buffer_base = 0x367a0,
        .buffer_size = 0x367a4,
        .buffer_size_shift = 8,
        .control_tracing = UINT32_C(0x80023d41),
        .control_idle = UINT32_C(0x80023d40),
        .token_mask = UINT32_C(0x003f0683),
        // Mesa and aqlprofile subtract the base on this generation only.
        .write_pointer_includes_base = true,
    },
    // These values produced decodable traces on gfx1201 in sequences that did
    // not read the trace control first. The sequences here have not run there.
    {
        .major = 12,
        .minor = 0,
        .verified_steppings = 0,
        // SPI_SQG_EVENT_CTL holds only the two event enables.
        .event_control = 0x31120,
        .event_control_tracing = 0x3,
        .event_control_idle = 0,
        .buffer_base = 0x3679c,
        .buffer_base_high = 0x367a0,
        .buffer_size = 0x36798,
        .buffer_size_shift = 0,
        // As GFX11 without realtime tokens, which have no field here. The
        // utilization timer sits one bit higher and the low-water offset is 4.
        .control_tracing = UINT32_C(0x80405d41),
        .control_idle = UINT32_C(0x80405d40),
        // The GFX11 selection plus barrier waits, without the
        // CP_ME_MC_RADDR register class.
        .token_mask = UINT32_C(0x083f4683),
        .write_pointer_includes_base = false,
    },
};

// Finds the workgroup processor to trace in shader array zero of one engine.
static bool amdf_gpu_trace_select_processor(uint32_t compute_unit_mask,
                                            uint32_t requested,
                                            uint32_t* out_processor) {
  for (uint32_t processor = 0; processor < 16; ++processor) {
    if (((compute_unit_mask >> (2 * processor)) & 3u) != 0 &&
        (requested == AMDF_GPU_TRACE_PROCESSOR_FIRST_ACTIVE ||
         requested == processor)) {
      *out_processor = processor;
      return true;
    }
  }
  return false;
}

amdf_status_t amdf_gpu_trace_layout_initialize(
    amdf_gpu_counter_target_t target,
    const amdf_gpu_umd_shader_topology_t* topology,
    const amdf_gpu_trace_selection_t* selection,
    amdf_gpu_trace_layout_t* out_layout) {
  amdf_gpu_trace_layout_t layout = {
      .type = out_layout->type,
      .structure_size = out_layout->structure_size,
      .next = out_layout->next,
      .simd = selection->simd,
      .storage_byte_length = AMDF_GPU_TRACE_RECORDS_BYTE_LENGTH,
      .engine_byte_length = selection->engine_byte_length,
      .address_alignment = AMDF_GPU_TRACE_ADDRESS_ALIGNMENT,
  };
  const uint32_t generation_count = sizeof(amdf_gpu_trace_generations) /
                                    sizeof(amdf_gpu_trace_generations[0]);
  while (
      layout.native_target < generation_count &&
      (amdf_gpu_trace_generations[layout.native_target].major != target.major ||
       amdf_gpu_trace_generations[layout.native_target].minor !=
           target.minor)) {
    ++layout.native_target;
  }
  if (layout.native_target == generation_count) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  if (selection->simd >= AMDF_GPU_TRACE_SIMD_COUNT ||
      selection->reserved != 0 ||
      selection->engine_byte_length <
          AMDF_GPU_TRACE_MINIMUM_ENGINE_BYTE_LENGTH ||
      selection->engine_byte_length >
          AMDF_GPU_TRACE_MAXIMUM_ENGINE_BYTE_LENGTH ||
      selection->engine_byte_length %
              AMDF_GPU_TRACE_ENGINE_BYTE_LENGTH_GRANULARITY !=
          0) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }

  const uint32_t all_engines = (1u << topology->shader_engine_count) - 1;
  const uint32_t engines = selection->shader_engine_mask != 0
                               ? selection->shader_engine_mask
                               : all_engines;
  if ((engines & ~all_engines) != 0) {
    return amdf_make_api_status(AMDF_STATUS_CODE_NOT_FOUND);
  }
  for (uint32_t engine = 0; engine < topology->shader_engine_count; ++engine) {
    if (((engines >> engine) & 1u) == 0) {
      continue;
    }
    uint32_t processor = 0;
    if (!amdf_gpu_trace_select_processor(
            topology->compute_unit_masks[engine][0],
            selection->workgroup_processor, &processor)) {
      if (selection->shader_engine_mask == 0) {
        // The topology lists engines that were fused off without processors.
        continue;
      }
      return amdf_make_api_status(AMDF_STATUS_CODE_NOT_FOUND);
    }
    layout.engines[layout.engine_count++] = (amdf_gpu_trace_engine_t){
        .shader_engine = engine,
        .workgroup_processor = processor,
        .byte_offset = layout.storage_byte_length,
    };
    layout.storage_byte_length += layout.engine_byte_length;
  }

  if (layout.engine_count == 0) {
    return amdf_make_api_status(AMDF_STATUS_CODE_NOT_FOUND);
  }

  const amdf_gpu_trace_generation_t* generation =
      &amdf_gpu_trace_generations[layout.native_target];
  layout.token_mask = generation->token_mask;
  if (target.stepping < 32 &&
      ((generation->verified_steppings >> target.stepping) & 1u) != 0) {
    layout.flags |= AMDF_GPU_TRACE_LAYOUT_FLAG_VERIFIED;
  }
  const uint32_t start_register_count =
      generation->buffer_base_high != 0 ? 8 : 6;
  layout.sequences[AMDF_GPU_TRACE_SEQUENCE_START] =
      (amdf_gpu_trace_sequence_info_t){
          .word_count =
              AMDF_GPU_PROFILING_EVENT_WORDS +
              3 * AMDF_GPU_PROFILING_REGISTER_WORDS +
              layout.engine_count *
                  (AMDF_GPU_PROFILING_COPY_WORDS +
                   start_register_count * AMDF_GPU_PROFILING_REGISTER_WORDS),
          .relocation_count =
              layout.engine_count * 2 * AMDF_GPU_TRACE_ADDRESS_RELOCATIONS,
      };
  layout.sequences[AMDF_GPU_TRACE_SEQUENCE_STOP] =
      (amdf_gpu_trace_sequence_info_t){
          .word_count =
              2 * AMDF_GPU_PROFILING_EVENT_WORDS +
              3 * AMDF_GPU_PROFILING_REGISTER_WORDS +
              layout.engine_count * (2 * AMDF_GPU_PROFILING_REGISTER_WORDS +
                                     2 * AMDF_GPU_PROFILING_WAIT_WORDS +
                                     3 * AMDF_GPU_PROFILING_COPY_WORDS),
          .relocation_count =
              layout.engine_count * 3 * AMDF_GPU_TRACE_ADDRESS_RELOCATIONS,
      };
  *out_layout = layout;
  return AMDF_STATUS_OK;
}

// Destination of encoded packets. Exactly one of the outputs is set: a
// relocation listing walks the same sequence without storing its commands.
typedef struct amdf_gpu_trace_encoder_t {
  // Command storage, or NULL when listing relocations.
  uint32_t* words;
  // Relocation storage, or NULL when storing commands.
  amdf_gpu_trace_relocation_t* relocations;
  // DWORDs emitted.
  uint32_t word_count;
  // Relocations emitted.
  uint32_t relocation_count;
  // Address given to the sequence.
  uint64_t address;
} amdf_gpu_trace_encoder_t;

static void amdf_gpu_trace_emit(amdf_gpu_trace_encoder_t* encoder,
                                uint32_t count, const uint32_t* values) {
  if (encoder->words != NULL) {
    memcpy(encoder->words + encoder->word_count, values, count * 4);
  }
  encoder->word_count += count;
}

// Records that a DWORD of the next packet depends on the storage address.
static void amdf_gpu_trace_relocate(amdf_gpu_trace_encoder_t* encoder,
                                    uint32_t packet_word, uint32_t shift,
                                    uint32_t base, uint64_t byte_offset) {
  if (encoder->relocations != NULL) {
    encoder->relocations[encoder->relocation_count] =
        (amdf_gpu_trace_relocation_t){
            .word_offset = encoder->word_count + packet_word,
            .shift = shift,
            .base = base,
            .byte_offset = byte_offset,
        };
  }
  ++encoder->relocation_count;
}

static void amdf_gpu_trace_emit_event(amdf_gpu_trace_encoder_t* encoder,
                                      uint32_t event) {
  uint32_t words[AMDF_GPU_PROFILING_EVENT_WORDS];
  amdf_gpu_profiling_pack_event(event, words);
  amdf_gpu_trace_emit(encoder, AMDF_GPU_PROFILING_EVENT_WORDS, words);
}

static void amdf_gpu_trace_emit_register(amdf_gpu_trace_encoder_t* encoder,
                                         uint32_t register_address,
                                         uint32_t value) {
  uint32_t words[AMDF_GPU_PROFILING_REGISTER_WORDS];
  amdf_gpu_profiling_pack_register(register_address, value, words);
  amdf_gpu_trace_emit(encoder, AMDF_GPU_PROFILING_REGISTER_WORDS, words);
}

// Writes base + ((address + byte_offset) >> shift) to a register.
static void amdf_gpu_trace_emit_address_register(
    amdf_gpu_trace_encoder_t* encoder, uint32_t register_address,
    uint64_t byte_offset, uint32_t shift, uint32_t base) {
  amdf_gpu_trace_relocate(encoder, AMDF_GPU_PROFILING_REGISTER_WORDS - 1, shift,
                          base, byte_offset);
  amdf_gpu_trace_emit_register(
      encoder, register_address,
      base + (uint32_t)((encoder->address + byte_offset) >> shift));
}

static void amdf_gpu_trace_emit_queue_enable(amdf_gpu_trace_encoder_t* encoder,
                                             uint32_t enabled) {
  uint32_t words[AMDF_GPU_PROFILING_REGISTER_WORDS];
  amdf_gpu_profiling_pack_queue_register(AMDF_GPU_TRACE_COMPUTE_ENABLE, enabled,
                                         words);
  amdf_gpu_trace_emit(encoder, AMDF_GPU_PROFILING_REGISTER_WORDS, words);
}

static void amdf_gpu_trace_emit_copy(amdf_gpu_trace_encoder_t* encoder,
                                     uint32_t register_address,
                                     uint64_t byte_offset) {
  uint32_t words[AMDF_GPU_PROFILING_COPY_WORDS];
  amdf_gpu_profiling_pack_copy(register_address, encoder->address + byte_offset,
                               words);
  amdf_gpu_trace_relocate(encoder, AMDF_GPU_PROFILING_COPY_ADDRESS_WORD, 0, 0,
                          byte_offset);
  amdf_gpu_trace_relocate(encoder, AMDF_GPU_PROFILING_COPY_ADDRESS_WORD + 1, 32,
                          0, byte_offset);
  amdf_gpu_trace_emit(encoder, AMDF_GPU_PROFILING_COPY_WORDS, words);
}

static void amdf_gpu_trace_emit_wait(amdf_gpu_trace_encoder_t* encoder,
                                     uint32_t comparison,
                                     uint32_t status_mask) {
  uint32_t words[AMDF_GPU_PROFILING_WAIT_WORDS];
  amdf_gpu_profiling_pack_wait(AMDF_GPU_TRACE_STATUS, comparison, 0,
                               status_mask, words);
  amdf_gpu_trace_emit(encoder, AMDF_GPU_PROFILING_WAIT_WORDS, words);
}

static void amdf_gpu_trace_emit_start(amdf_gpu_trace_encoder_t* encoder,
                                      const amdf_gpu_trace_layout_t* layout) {
  const amdf_gpu_trace_generation_t* generation =
      &amdf_gpu_trace_generations[layout->native_target];
  // Earlier work on this queue is not traced.
  amdf_gpu_trace_emit_event(encoder, AMDF_GPU_PROFILING_EVENT_COMPUTE_FLUSH);
  amdf_gpu_trace_emit_register(encoder, generation->event_control,
                               generation->event_control_tracing);
  for (uint32_t i = 0; i < layout->engine_count; ++i) {
    const amdf_gpu_trace_engine_t* engine = &layout->engines[i];
    amdf_gpu_trace_emit_register(
        encoder, AMDF_GPU_PROFILING_GRAPHICS_INDEX,
        AMDF_GPU_TRACE_ENGINE_INDEX(engine->shader_engine));
    // What another collector left, read before anything is written.
    amdf_gpu_trace_emit_copy(encoder, AMDF_GPU_TRACE_CONTROL,
                             i * sizeof(amdf_gpu_trace_record_t) +
                                 offsetof(amdf_gpu_trace_record_t, control));
    // The size precedes the base.
    const uint32_t size = (uint32_t)(layout->engine_byte_length >> 12)
                          << generation->buffer_size_shift;
    if (generation->buffer_base_high != 0) {
      amdf_gpu_trace_emit_register(encoder, generation->buffer_size, size);
      amdf_gpu_trace_emit_address_register(encoder, generation->buffer_base,
                                           engine->byte_offset, 12, 0);
      amdf_gpu_trace_emit_address_register(
          encoder, generation->buffer_base_high, engine->byte_offset, 44, 0);
      // Programming the buffer does not reset the pointer.
      amdf_gpu_trace_emit_register(encoder, AMDF_GPU_TRACE_WRITE_POINTER, 0);
    } else {
      amdf_gpu_trace_emit_address_register(encoder, generation->buffer_size,
                                           engine->byte_offset, 44, size);
      amdf_gpu_trace_emit_address_register(encoder, generation->buffer_base,
                                           engine->byte_offset, 12, 0);
    }
    amdf_gpu_trace_emit_register(encoder, AMDF_GPU_TRACE_MASK,
                                 AMDF_GPU_TRACE_MASK_WAVE_TYPES |
                                     (engine->workgroup_processor << 4) |
                                     layout->simd);
    amdf_gpu_trace_emit_register(encoder, AMDF_GPU_TRACE_TOKEN_MASK,
                                 layout->token_mask);
    // Last: the mode bit starts the trace on this engine.
    amdf_gpu_trace_emit_register(encoder, AMDF_GPU_TRACE_CONTROL,
                                 generation->control_tracing);
  }
  amdf_gpu_trace_emit_register(encoder, AMDF_GPU_PROFILING_GRAPHICS_INDEX,
                               AMDF_GPU_PROFILING_BROADCAST);
  amdf_gpu_trace_emit_queue_enable(encoder, 1);
}

static void amdf_gpu_trace_emit_stop(amdf_gpu_trace_encoder_t* encoder,
                                     const amdf_gpu_trace_layout_t* layout) {
  const amdf_gpu_trace_generation_t* generation =
      &amdf_gpu_trace_generations[layout->native_target];
  // Every traced wave has left the shader core before the finish event.
  amdf_gpu_trace_emit_event(encoder, AMDF_GPU_PROFILING_EVENT_COMPUTE_FLUSH);
  amdf_gpu_trace_emit_queue_enable(encoder, 0);
  amdf_gpu_trace_emit_event(encoder,
                            AMDF_GPU_PROFILING_EVENT_THREAD_TRACE_FINISH);
  for (uint32_t i = 0; i < layout->engine_count; ++i) {
    amdf_gpu_trace_emit_register(
        encoder, AMDF_GPU_PROFILING_GRAPHICS_INDEX,
        AMDF_GPU_TRACE_ENGINE_INDEX(layout->engines[i].shader_engine));
    amdf_gpu_trace_emit_wait(encoder, AMDF_GPU_PROFILING_WAIT_NOT_EQUAL,
                             AMDF_GPU_TRACE_STATUS_FINISH_DONE_MASK);
    amdf_gpu_trace_emit_register(encoder, AMDF_GPU_TRACE_CONTROL,
                                 generation->control_idle);
    amdf_gpu_trace_emit_wait(encoder, AMDF_GPU_PROFILING_WAIT_EQUAL,
                             AMDF_GPU_TRACE_STATUS_BUSY_MASK);
    const uint64_t record = i * sizeof(amdf_gpu_trace_record_t);
    amdf_gpu_trace_emit_copy(
        encoder, AMDF_GPU_TRACE_WRITE_POINTER,
        record + offsetof(amdf_gpu_trace_record_t, write_pointer));
    amdf_gpu_trace_emit_copy(
        encoder, AMDF_GPU_TRACE_STATUS,
        record + offsetof(amdf_gpu_trace_record_t, status));
    amdf_gpu_trace_emit_copy(
        encoder, AMDF_GPU_TRACE_DROPPED_COUNT,
        record + offsetof(amdf_gpu_trace_record_t, dropped_count));
  }
  amdf_gpu_trace_emit_register(encoder, AMDF_GPU_PROFILING_GRAPHICS_INDEX,
                               AMDF_GPU_PROFILING_BROADCAST);
  amdf_gpu_trace_emit_register(encoder, generation->event_control,
                               generation->event_control_idle);
}

static void amdf_gpu_trace_emit_sequence(amdf_gpu_trace_encoder_t* encoder,
                                         const amdf_gpu_trace_layout_t* layout,
                                         amdf_gpu_trace_sequence_t sequence) {
  if (sequence == AMDF_GPU_TRACE_SEQUENCE_START) {
    amdf_gpu_trace_emit_start(encoder, layout);
  } else {
    amdf_gpu_trace_emit_stop(encoder, layout);
  }
  amdf_assert(encoder->word_count == layout->sequences[sequence].word_count);
  amdf_assert(encoder->relocation_count ==
              layout->sequences[sequence].relocation_count);
}

// Returns whether every buffer lies at an address the registers can hold.
static bool amdf_gpu_trace_address_is_valid(
    const amdf_gpu_trace_layout_t* layout, uint64_t address) {
  const uint64_t limit = UINT64_C(1) << 48;
  return (address & (layout->address_alignment - 1)) == 0 && address < limit &&
         layout->storage_byte_length <= limit - address;
}

amdf_status_t AMDF_CALL amdf_gpu_trace_layout_encode(
    const amdf_gpu_trace_layout_t* layout, amdf_gpu_trace_sequence_t sequence,
    uint64_t address, uint32_t word_capacity, uint32_t* out_words) {
  if (layout == NULL || out_words == NULL ||
      sequence >= AMDF_GPU_TRACE_SEQUENCE_COUNT ||
      !amdf_gpu_trace_address_is_valid(layout, address)) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  if (word_capacity < layout->sequences[sequence].word_count) {
    return amdf_make_api_status(AMDF_STATUS_CODE_BUFFER_TOO_SMALL);
  }
  amdf_gpu_trace_encoder_t encoder = {.words = out_words, .address = address};
  amdf_gpu_trace_emit_sequence(&encoder, layout, sequence);
  return AMDF_STATUS_OK;
}

amdf_status_t AMDF_CALL amdf_gpu_trace_layout_query_relocations(
    const amdf_gpu_trace_layout_t* layout, amdf_gpu_trace_sequence_t sequence,
    uint32_t capacity, amdf_gpu_trace_relocation_t* out_relocations) {
  if (layout == NULL || out_relocations == NULL ||
      sequence >= AMDF_GPU_TRACE_SEQUENCE_COUNT) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  if (capacity < layout->sequences[sequence].relocation_count) {
    return amdf_make_api_status(AMDF_STATUS_CODE_BUFFER_TOO_SMALL);
  }
  amdf_gpu_trace_encoder_t encoder = {.relocations = out_relocations};
  amdf_gpu_trace_emit_sequence(&encoder, layout, sequence);
  return AMDF_STATUS_OK;
}

amdf_status_t AMDF_CALL amdf_gpu_trace_layout_decode(
    const amdf_gpu_trace_layout_t* layout, uint64_t address,
    const void* storage, uint32_t result_capacity,
    amdf_gpu_trace_result_t* out_results) {
  if (layout == NULL || storage == NULL || out_results == NULL ||
      !amdf_gpu_trace_address_is_valid(layout, address)) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  if (result_capacity < layout->engine_count) {
    return amdf_make_api_status(AMDF_STATUS_CODE_BUFFER_TOO_SMALL);
  }
  const bool includes_base = amdf_gpu_trace_generations[layout->native_target]
                                 .write_pointer_includes_base;
  for (uint32_t i = 0; i < layout->engine_count; ++i) {
    amdf_gpu_trace_record_t record;
    memcpy(&record, (const uint8_t*)storage + i * sizeof(record),
           sizeof(record));
    uint32_t offset = record.write_pointer;
    if (includes_base) {
      offset -= (uint32_t)((address + layout->engines[i].byte_offset) >> 5);
    }
    offset &= AMDF_GPU_TRACE_WRITE_POINTER_MASK;
    const uint64_t byte_length = (uint64_t)offset * 32;
    amdf_gpu_trace_result_t result = {
        .byte_length = byte_length < layout->engine_byte_length
                           ? byte_length
                           : layout->engine_byte_length,
        .dropped_count = record.dropped_count,
        .native_status = record.status,
    };
    if ((record.status & AMDF_GPU_TRACE_STATUS_FINISH_DONE_MASK) != 0) {
      result.flags |= AMDF_GPU_TRACE_RESULT_FLAG_FINISHED;
    }
    // The pointer stops one 32-byte unit short of a full buffer.
    if (byte_length + 32 >= layout->engine_byte_length) {
      result.flags |= AMDF_GPU_TRACE_RESULT_FLAG_BUFFER_FULL;
    }
    if ((record.status & AMDF_GPU_TRACE_STATUS_WRITE_ERROR_MASK) != 0) {
      result.flags |= AMDF_GPU_TRACE_RESULT_FLAG_WRITE_ERROR;
    }
    if ((record.control & AMDF_GPU_TRACE_CONTROL_MODE_MASK) != 0) {
      result.flags |= AMDF_GPU_TRACE_RESULT_FLAG_FOREIGN_STATE;
    }
    out_results[i] = result;
  }
  return AMDF_STATUS_OK;
}
