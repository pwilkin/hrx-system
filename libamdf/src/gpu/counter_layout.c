// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/gpu/counter_layout.h"

#include <stddef.h>
#include <string.h>

enum {
  // SQG has eight 64-bit counters with consecutive selects.
  AMDF_GPU_COUNTER_ENGINE_SLOT_COUNT = 8,
  // SQ pairs select 2k with 32-bit result k. Four pairs have been exercised;
  // the block has eight.
  AMDF_GPU_COUNTER_PROCESSOR_SLOT_COUNT = 4,
  // Registers START copies before its first write.
  AMDF_GPU_COUNTER_STATE_WORD_COUNT = 3,

  // Packet lengths in DWORDs.
  AMDF_GPU_COUNTER_FLUSH_WORDS = 2,
  AMDF_GPU_COUNTER_REGISTER_WORDS = 3,
  AMDF_GPU_COUNTER_COPY_WORDS = 6,
  // A copy ends with its destination address pair.
  AMDF_GPU_COUNTER_COPY_ADDRESS_WORD = AMDF_GPU_COUNTER_COPY_WORDS - 2,
};

// Event numbers of one generation in catalog order.
enum { AMDF_GPU_COUNTER_CATALOG_COUNT = 12 };

// Generation-independent description of one event.
typedef struct amdf_gpu_counter_event_t {
  // Public semantic identity.
  amdf_gpu_counter_id_t id;
  // Block instance owning the counter; selects SQG or SQ.
  amdf_gpu_counter_scope_t scope;
  // Unit of the native value.
  amdf_gpu_counter_unit_t unit;
  // The count was compared with a prediction on the verified steppings. The
  // cycle events and context saves have no independent prediction.
  bool predictable;
  // Native name.
  const char* name;
  // What one event is.
  const char* description;
} amdf_gpu_counter_event_t;

static const amdf_gpu_counter_event_t
    amdf_gpu_counter_events[AMDF_GPU_COUNTER_CATALOG_COUNT] = {
        {AMDF_GPU_COUNTER_ID_SQG_WAVES, AMDF_GPU_COUNTER_SCOPE_SHADER_ENGINE,
         AMDF_GPU_COUNTER_UNIT_COUNT, true, "SQG_WAVES",
         "Waves launched, per shader engine"},
        {AMDF_GPU_COUNTER_ID_SQG_WAVES_32, AMDF_GPU_COUNTER_SCOPE_SHADER_ENGINE,
         AMDF_GPU_COUNTER_UNIT_COUNT, true, "SQG_WAVES_32",
         "32-lane waves launched, per shader engine"},
        {AMDF_GPU_COUNTER_ID_SQG_WAVES_64, AMDF_GPU_COUNTER_SCOPE_SHADER_ENGINE,
         AMDF_GPU_COUNTER_UNIT_COUNT, true, "SQG_WAVES_64",
         "64-lane waves launched, per shader engine"},
        {AMDF_GPU_COUNTER_ID_SQG_ITEMS, AMDF_GPU_COUNTER_SCOPE_SHADER_ENGINE,
         AMDF_GPU_COUNTER_UNIT_COUNT, true, "SQG_ITEMS",
         "Workitems launched, per shader engine"},
        {AMDF_GPU_COUNTER_ID_SQG_BUSY_CYCLES,
         AMDF_GPU_COUNTER_SCOPE_SHADER_ENGINE,
         AMDF_GPU_COUNTER_UNIT_SHADER_CYCLES, false, "SQG_BUSY_CYCLES",
         "Clock cycles with at least one wave in the shader engine"},
        {AMDF_GPU_COUNTER_ID_SQG_WAVE_CYCLES,
         AMDF_GPU_COUNTER_SCOPE_SHADER_ENGINE,
         AMDF_GPU_COUNTER_UNIT_SHADER_CYCLES, false, "SQG_WAVE_CYCLES",
         "Clock cycles summed over the waves in the shader engine"},
        {AMDF_GPU_COUNTER_ID_SQG_CYCLES, AMDF_GPU_COUNTER_SCOPE_SHADER_ENGINE,
         AMDF_GPU_COUNTER_UNIT_SHADER_CYCLES, false, "SQG_CYCLES",
         "Clock cycles while counting, per shader engine"},
        {AMDF_GPU_COUNTER_ID_SQG_WAVES_SAVED,
         AMDF_GPU_COUNTER_SCOPE_SHADER_ENGINE, AMDF_GPU_COUNTER_UNIT_COUNT,
         false, "SQG_WAVES_SAVED",
         "Waves saved by a context switch, per shader engine"},
        {AMDF_GPU_COUNTER_ID_SQ_WAVES,
         AMDF_GPU_COUNTER_SCOPE_WORKGROUP_PROCESSOR,
         AMDF_GPU_COUNTER_UNIT_COUNT, true, "SQ_WAVES",
         "Waves launched, per workgroup processor"},
        {AMDF_GPU_COUNTER_ID_SQ_INSTS_VALU,
         AMDF_GPU_COUNTER_SCOPE_WORKGROUP_PROCESSOR,
         AMDF_GPU_COUNTER_UNIT_COUNT, true, "SQ_INSTS_VALU",
         "Vector ALU instructions issued, per workgroup processor"},
        {AMDF_GPU_COUNTER_ID_SQ_INSTS_SALU,
         AMDF_GPU_COUNTER_SCOPE_WORKGROUP_PROCESSOR,
         AMDF_GPU_COUNTER_UNIT_COUNT, true, "SQ_INSTS_SALU",
         "Scalar ALU instructions issued, per workgroup processor"},
        {AMDF_GPU_COUNTER_ID_SQ_INSTS_ALL,
         AMDF_GPU_COUNTER_SCOPE_WORKGROUP_PROCESSOR,
         AMDF_GPU_COUNTER_UNIT_COUNT, true, "SQ_INSTS_ALL",
         "Instructions issued, per workgroup processor"},
};

// Register byte addresses and control values. GFX11.0, GFX11.5 and GFX12.0
// share every address and field layout used here.
enum {
  // GRBM_GFX_INDEX and its full-broadcast value.
  AMDF_GPU_COUNTER_GRAPHICS_INDEX = 0x30800,
  // CP_PERFMON_CNTL.
  AMDF_GPU_COUNTER_CONTROL = 0x36020,
  // SQ_PERFCOUNTER0_SELECT; usable select 2k is 8k above.
  AMDF_GPU_COUNTER_PROCESSOR_SELECT = 0x36700,
  // SQG_PERFCOUNTER0_SELECT; select n is 4n above.
  AMDF_GPU_COUNTER_ENGINE_SELECT = 0x36740,
  // SQG_PERFCOUNTER_CTRL and SQG_PERFCOUNTER_CTRL2.
  AMDF_GPU_COUNTER_ENGINE_CONTROL = 0x36760,
  AMDF_GPU_COUNTER_ENGINE_FILTER = 0x36768,
  // SQ_PERFCOUNTER_CTRL and SQ_PERFCOUNTER_CTRL2.
  AMDF_GPU_COUNTER_PROCESSOR_CONTROL = 0x36780,
  AMDF_GPU_COUNTER_PROCESSOR_FILTER = 0x36788,
  // SQ_PERFCOUNTER0_LO; result k is 8k above.
  AMDF_GPU_COUNTER_PROCESSOR_RESULT = 0x34700,
  // SQG_PERFCOUNTER0_LO; result n is 8n above, its high half 4 further.
  AMDF_GPU_COUNTER_ENGINE_RESULT = 0x34790,
  // COMPUTE_PERFCOUNT_ENABLE.
  AMDF_GPU_COUNTER_COMPUTE_ENABLE = 0xb82c,

  // PERFMON_STATE: disable and reset, start, stop.
  AMDF_GPU_COUNTER_CONTROL_RESET = 0,
  AMDF_GPU_COUNTER_CONTROL_START = 1,
  AMDF_GPU_COUNTER_CONTROL_STOP = 2,
  // PERFMON_SAMPLE_ENABLE latches the result registers while counting
  // continues. Unlatched result registers read zero.
  AMDF_GPU_COUNTER_CONTROL_SAMPLE = 0x401,
  // PS, GS, HS and CS stage enables.
  AMDF_GPU_COUNTER_STAGES = 0x55,
  // Admits VMIDs 0 to 15 and leaves FORCE_EN (bit 0) clear, so only queues
  // that set their own enable count.
  AMDF_GPU_COUNTER_FILTER_DEFAULT = 0x1fffe,
  // Reset default of every select register.
  AMDF_GPU_COUNTER_SELECT_DEFAULT = 0x1ff,
  // SQG_PERFCOUNTER_CTRL.DISABLE_ME1PIPE3_PERF on GFX12.
  AMDF_GPU_COUNTER_ENGINE_CONTROL_TOGGLE = 1 << 19,

  // Reads of the toggled register before the results of an engine are read.
  // Each one waits for its memory write, which gives the toggle time to land.
  // Only the last value is kept.
  AMDF_GPU_COUNTER_SYNCHRONIZATION_READS = 8,
};
#define AMDF_GPU_COUNTER_BROADCAST UINT32_C(0xe0000000)
#define AMDF_GPU_COUNTER_ENGINE_INDEX(engine) \
  (((engine) << 16) | UINT32_C(0x60000000))

// One GFX IP minor version.
typedef struct amdf_gpu_counter_generation_t {
  // GFX IP major and minor version of the row.
  uint32_t major;
  uint32_t minor;
  // Steppings on which these sequences ran and predictable events matched.
  uint32_t verified_steppings;
  // GFX12 lets a result read overtake the latch request. The sample then
  // toggles an SQG control bit on every engine and records what reads back. A
  // wait for the bit would have no limit, and another queue or process that
  // writes the register at that moment would hang this one.
  bool synchronizes_samples;
  // SQG_PERF_SEL and SQ_PERF_SEL numbers in catalog order.
  uint16_t events[AMDF_GPU_COUNTER_CATALOG_COUNT];
} amdf_gpu_counter_generation_t;

static const amdf_gpu_counter_generation_t amdf_gpu_counter_generations[] = {
    {11,
     5,
     1u << 1,
     false,
     {0x14, 0x15, 0x16, 0x18, 0x10, 0x11, 0x0f, 0x0d, 0x04, 0x3e, 0x3a, 0x30}},
    {11,
     0,
     0,
     false,
     {0x14, 0x15, 0x16, 0x18, 0x10, 0x11, 0x0f, 0x0d, 0x04, 0x3e, 0x3a, 0x30}},
    // The event numbers matched on gfx1201 with a sequence that lacked the
    // sample synchronization. This sequence has not run there.
    {12,
     0,
     0,
     true,
     {0x13, 0x14, 0x15, 0x17, 0x0f, 0x10, 0x0e, 0x0c, 0x04, 0x32, 0x2e, 0x27}},
};

static const amdf_gpu_counter_generation_t* amdf_gpu_counter_generation(
    amdf_gpu_counter_target_t target, uint32_t* out_ordinal) {
  for (uint32_t i = 0; i < sizeof(amdf_gpu_counter_generations) /
                               sizeof(amdf_gpu_counter_generations[0]);
       ++i) {
    if (amdf_gpu_counter_generations[i].major == target.major &&
        amdf_gpu_counter_generations[i].minor == target.minor) {
      *out_ordinal = i;
      return &amdf_gpu_counter_generations[i];
    }
  }
  return NULL;
}

// Writes active processors in shader-engine, array, index order and returns
// their complete count, which can exceed the capacity.
static uint32_t amdf_gpu_counter_processors(
    const amdf_gpu_umd_shader_topology_t* topology, uint32_t capacity,
    amdf_gpu_counter_processor_t* out_processors) {
  uint32_t count = 0;
  for (uint32_t engine = 0; engine < topology->shader_engine_count; ++engine) {
    for (uint32_t array = 0; array < topology->shader_array_count; ++array) {
      const uint32_t mask = topology->compute_unit_masks[engine][array];
      for (uint32_t processor = 0; processor < 16; ++processor) {
        if (((mask >> (2 * processor)) & 3u) == 0) {
          continue;
        }
        if (count < capacity) {
          out_processors[count] = (amdf_gpu_counter_processor_t){
              .shader_engine = (uint8_t)engine,
              .shader_array = (uint8_t)array,
              .workgroup_processor = (uint8_t)processor,
          };
        }
        ++count;
      }
    }
  }
  return count;
}

amdf_status_t amdf_gpu_counter_catalog_enumerate(
    amdf_gpu_counter_target_t target,
    const amdf_gpu_umd_shader_topology_t* topology, uint32_t capacity,
    amdf_gpu_counter_info_t* out_infos, uint32_t* out_count) {
  uint32_t ordinal = 0;
  const amdf_gpu_counter_generation_t* generation =
      amdf_gpu_counter_generation(target, &ordinal);
  if (generation == NULL) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  const bool verified =
      target.stepping < 32 &&
      ((generation->verified_steppings >> target.stepping) & 1u) != 0;
  const uint32_t processor_count =
      amdf_gpu_counter_processors(topology, 0, NULL);
  const uint32_t copy_count = capacity < AMDF_GPU_COUNTER_CATALOG_COUNT
                                  ? capacity
                                  : AMDF_GPU_COUNTER_CATALOG_COUNT;
  for (uint32_t i = 0; i < copy_count; ++i) {
    const amdf_gpu_counter_event_t* event = &amdf_gpu_counter_events[i];
    const bool engine = event->scope == AMDF_GPU_COUNTER_SCOPE_SHADER_ENGINE;
    out_infos[i] = (amdf_gpu_counter_info_t){
        .id = event->id,
        .scope = event->scope,
        .unit = event->unit,
        .flags =
            verified && event->predictable ? AMDF_GPU_COUNTER_FLAG_VERIFIED : 0,
        .instance_count =
            engine ? topology->shader_engine_count : processor_count,
        .bit_count = engine ? 64 : 32,
        .simultaneous_count = engine ? AMDF_GPU_COUNTER_ENGINE_SLOT_COUNT
                                     : AMDF_GPU_COUNTER_PROCESSOR_SLOT_COUNT,
        .native_event = generation->events[i],
        .name = event->name,
        .block_name = engine ? "SQG" : "SQ",
        .description = event->description,
    };
  }
  *out_count = AMDF_GPU_COUNTER_CATALOG_COUNT;
  return capacity != 0 && capacity < AMDF_GPU_COUNTER_CATALOG_COUNT
             ? amdf_make_api_status(AMDF_STATUS_CODE_BUFFER_TOO_SMALL)
             : AMDF_STATUS_OK;
}

// SQG_PERFCOUNTER_CTRL while a synchronized sample is read. START leaves the
// toggle clear, so each sample writes the opposite of the current value and the
// readback observes this write rather than an older one.
static uint32_t amdf_gpu_counter_synchronization_value(bool ending) {
  return AMDF_GPU_COUNTER_STAGES |
         (ending ? 0u : (uint32_t)AMDF_GPU_COUNTER_ENGINE_CONTROL_TOGGLE);
}

static uint32_t amdf_gpu_counter_scope_count(
    const amdf_gpu_counter_layout_t* layout, amdf_gpu_counter_scope_t scope) {
  uint32_t count = 0;
  for (uint32_t i = 0; i < layout->counter_count; ++i) {
    count += layout->counters[i].scope == scope;
  }
  return count;
}

amdf_status_t amdf_gpu_counter_layout_initialize(
    amdf_gpu_counter_target_t target,
    const amdf_gpu_umd_shader_topology_t* topology, uint32_t counter_count,
    const amdf_gpu_counter_id_t* counter_ids,
    amdf_gpu_counter_layout_t* out_layout) {
  if (counter_count == 0 || counter_ids == NULL) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  amdf_gpu_counter_layout_t layout = {
      .type = out_layout->type,
      .structure_size = out_layout->structure_size,
      .next = out_layout->next,
      .state_byte_length = AMDF_GPU_COUNTER_STATE_WORD_COUNT * 4,
      .address_alignment = 8,
      .shader_engine_count = topology->shader_engine_count,
  };
  const amdf_gpu_counter_generation_t* generation =
      amdf_gpu_counter_generation(target, &layout.native_target);
  if (generation == NULL) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  if (counter_count > AMDF_GPU_COUNTER_LAYOUT_COUNTER_CAPACITY) {
    return amdf_make_api_status(AMDF_STATUS_CODE_RESOURCE_EXHAUSTED);
  }

  const uint32_t processor_count = amdf_gpu_counter_processors(
      topology, AMDF_GPU_COUNTER_LAYOUT_PROCESSOR_CAPACITY, layout.processors);
  uint32_t engine_slot_count = 0;
  uint32_t processor_slot_count = 0;
  for (uint32_t i = 0; i < counter_count; ++i) {
    uint32_t event_ordinal = 0;
    while (event_ordinal < AMDF_GPU_COUNTER_CATALOG_COUNT &&
           amdf_gpu_counter_events[event_ordinal].id != counter_ids[i]) {
      ++event_ordinal;
    }
    if (event_ordinal == AMDF_GPU_COUNTER_CATALOG_COUNT) {
      return amdf_make_api_status(AMDF_STATUS_CODE_NOT_FOUND);
    }
    for (uint32_t j = 0; j < i; ++j) {
      if (counter_ids[j] == counter_ids[i]) {
        return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
      }
    }
    const amdf_gpu_counter_event_t* event =
        &amdf_gpu_counter_events[event_ordinal];
    const bool engine = event->scope == AMDF_GPU_COUNTER_SCOPE_SHADER_ENGINE;
    layout.counters[i] = (amdf_gpu_counter_selection_t){
        .id = event->id,
        .native_event = generation->events[event_ordinal],
        .value_offset = layout.value_count,
        .value_count = engine ? topology->shader_engine_count : processor_count,
        .scope = event->scope,
        .slot = engine ? engine_slot_count++ : processor_slot_count++,
    };
    layout.value_count += layout.counters[i].value_count;
  }
  layout.counter_count = counter_count;
  if (engine_slot_count > AMDF_GPU_COUNTER_ENGINE_SLOT_COUNT ||
      processor_slot_count > AMDF_GPU_COUNTER_PROCESSOR_SLOT_COUNT) {
    return amdf_make_api_status(AMDF_STATUS_CODE_RESOURCE_EXHAUSTED);
  }
  if (processor_slot_count == 0) {
    memset(layout.processors, 0, sizeof(layout.processors));
  } else if (processor_count == 0 ||
             processor_count > AMDF_GPU_COUNTER_LAYOUT_PROCESSOR_CAPACITY) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  } else {
    layout.processor_count = processor_count;
  }
  // Every value occupies eight bytes. A 32-bit counter fills the low half. The
  // synchronization readback of each engine follows the values.
  layout.sample_byte_length = layout.value_count * 8;
  const uint32_t synchronized_engine_count =
      generation->synchronizes_samples ? layout.shader_engine_count : 0;
  layout.sample_byte_length += (synchronized_engine_count + 1) / 2 * 8;

  const uint32_t sample_copy_count =
      synchronized_engine_count * AMDF_GPU_COUNTER_SYNCHRONIZATION_READS +
      2 * engine_slot_count * layout.shader_engine_count +
      processor_slot_count * layout.processor_count;
  const amdf_gpu_counter_sequence_info_t sample = {
      .word_count =
          2 * AMDF_GPU_COUNTER_FLUSH_WORDS +
          2 * AMDF_GPU_COUNTER_REGISTER_WORDS +
          synchronized_engine_count * 2 * AMDF_GPU_COUNTER_REGISTER_WORDS +
          (engine_slot_count
               ? layout.shader_engine_count * AMDF_GPU_COUNTER_REGISTER_WORDS
               : 0) +
          layout.processor_count * AMDF_GPU_COUNTER_REGISTER_WORDS +
          sample_copy_count * AMDF_GPU_COUNTER_COPY_WORDS +
          AMDF_GPU_COUNTER_REGISTER_WORDS,
      .relocation_count = sample_copy_count,
  };
  layout.sequences[AMDF_GPU_COUNTER_SEQUENCE_START] =
      (amdf_gpu_counter_sequence_info_t){
          .word_count =
              2 * AMDF_GPU_COUNTER_FLUSH_WORDS +
              AMDF_GPU_COUNTER_STATE_WORD_COUNT * AMDF_GPU_COUNTER_COPY_WORDS +
              (10 + counter_count) * AMDF_GPU_COUNTER_REGISTER_WORDS,
          .relocation_count = AMDF_GPU_COUNTER_STATE_WORD_COUNT,
      };
  layout.sequences[AMDF_GPU_COUNTER_SEQUENCE_SAMPLE_BEGIN] = sample;
  layout.sequences[AMDF_GPU_COUNTER_SEQUENCE_SAMPLE_END] = sample;
  layout.sequences[AMDF_GPU_COUNTER_SEQUENCE_STOP] =
      (amdf_gpu_counter_sequence_info_t){
          .word_count = AMDF_GPU_COUNTER_FLUSH_WORDS +
                        (9 + counter_count) * AMDF_GPU_COUNTER_REGISTER_WORDS,
      };
  *out_layout = layout;
  return AMDF_STATUS_OK;
}

// Destination of encoded packets. Exactly one of the outputs is set: a
// relocation listing walks the same sequence without storing its commands.
typedef struct amdf_gpu_counter_encoder_t {
  // Command storage, or NULL when listing relocations.
  uint32_t* words;
  // Relocation storage, or NULL when storing commands.
  amdf_gpu_counter_relocation_t* relocations;
  // DWORDs emitted.
  uint32_t word_count;
  // Relocations emitted.
  uint32_t relocation_count;
  // Address given to the sequence.
  uint64_t address;
} amdf_gpu_counter_encoder_t;

static void amdf_gpu_counter_emit(amdf_gpu_counter_encoder_t* encoder,
                                  uint32_t count, const uint32_t* values) {
  if (encoder->words != NULL) {
    memcpy(encoder->words + encoder->word_count, values, count * 4);
  }
  encoder->word_count += count;
}

// CS_PARTIAL_FLUSH: later packets wait for earlier waves on this queue.
static void amdf_gpu_counter_emit_flush(amdf_gpu_counter_encoder_t* encoder) {
  const uint32_t words[AMDF_GPU_COUNTER_FLUSH_WORDS] = {
      UINT32_C(0xc0004600),
      UINT32_C(0x80000407),
  };
  amdf_gpu_counter_emit(encoder, AMDF_GPU_COUNTER_FLUSH_WORDS, words);
}

// SET_UCONFIG_REG of one register.
static void amdf_gpu_counter_emit_register(amdf_gpu_counter_encoder_t* encoder,
                                           uint32_t register_address,
                                           uint32_t value) {
  const uint32_t words[AMDF_GPU_COUNTER_REGISTER_WORDS] = {
      UINT32_C(0xc0017900),
      (register_address - 0x30000) >> 2,
      value,
  };
  amdf_gpu_counter_emit(encoder, AMDF_GPU_COUNTER_REGISTER_WORDS, words);
}

static void amdf_gpu_counter_emit_broadcast(
    amdf_gpu_counter_encoder_t* encoder) {
  amdf_gpu_counter_emit_register(encoder, AMDF_GPU_COUNTER_GRAPHICS_INDEX,
                                 AMDF_GPU_COUNTER_BROADCAST);
}

// SET_SH_REG of COMPUTE_PERFCOUNT_ENABLE for this queue.
static void amdf_gpu_counter_emit_queue_enable(
    amdf_gpu_counter_encoder_t* encoder, uint32_t enabled) {
  const uint32_t words[AMDF_GPU_COUNTER_REGISTER_WORDS] = {
      UINT32_C(0xc0017602),
      (AMDF_GPU_COUNTER_COMPUTE_ENABLE - 0xb000) >> 2,
      enabled,
  };
  amdf_gpu_counter_emit(encoder, AMDF_GPU_COUNTER_REGISTER_WORDS, words);
}

// Confirmed 32-bit COPY_DATA from a performance register through TC/L2.
static void amdf_gpu_counter_emit_copy(amdf_gpu_counter_encoder_t* encoder,
                                       uint32_t register_address,
                                       uint32_t byte_offset) {
  const uint64_t address = encoder->address + byte_offset;
  const uint32_t words[AMDF_GPU_COUNTER_COPY_WORDS] = {
      UINT32_C(0xc0044000),  4u | (2u << 8) | (1u << 20),
      register_address >> 2, 0,
      (uint32_t)address,     (uint32_t)(address >> 32),
  };
  if (encoder->relocations != NULL) {
    encoder->relocations[encoder->relocation_count] =
        (amdf_gpu_counter_relocation_t){
            .word_offset =
                encoder->word_count + AMDF_GPU_COUNTER_COPY_ADDRESS_WORD,
            .byte_offset = byte_offset,
        };
  }
  ++encoder->relocation_count;
  amdf_gpu_counter_emit(encoder, AMDF_GPU_COUNTER_COPY_WORDS, words);
}

static uint32_t amdf_gpu_counter_select_register(
    const amdf_gpu_counter_selection_t* counter) {
  return counter->scope == AMDF_GPU_COUNTER_SCOPE_SHADER_ENGINE
             ? AMDF_GPU_COUNTER_ENGINE_SELECT + 4 * counter->slot
             : AMDF_GPU_COUNTER_PROCESSOR_SELECT + 8 * counter->slot;
}

static void amdf_gpu_counter_emit_start(
    amdf_gpu_counter_encoder_t* encoder,
    const amdf_gpu_counter_layout_t* layout) {
  // Earlier work on this queue is not counted.
  amdf_gpu_counter_emit_flush(encoder);
  amdf_gpu_counter_emit_broadcast(encoder);
  // What another collector left, read before anything is written.
  amdf_gpu_counter_emit_copy(encoder, AMDF_GPU_COUNTER_CONTROL, 0);
  amdf_gpu_counter_emit_copy(encoder, AMDF_GPU_COUNTER_ENGINE_CONTROL, 4);
  amdf_gpu_counter_emit_copy(encoder, AMDF_GPU_COUNTER_ENGINE_SELECT, 8);
  // Counting stays off and every counter is cleared while selects change.
  amdf_gpu_counter_emit_register(encoder, AMDF_GPU_COUNTER_CONTROL,
                                 AMDF_GPU_COUNTER_CONTROL_RESET);
  amdf_gpu_counter_emit_register(encoder, AMDF_GPU_COUNTER_PROCESSOR_CONTROL,
                                 AMDF_GPU_COUNTER_STAGES);
  amdf_gpu_counter_emit_register(encoder, AMDF_GPU_COUNTER_PROCESSOR_FILTER,
                                 AMDF_GPU_COUNTER_FILTER_DEFAULT);
  amdf_gpu_counter_emit_register(encoder, AMDF_GPU_COUNTER_ENGINE_FILTER,
                                 AMDF_GPU_COUNTER_FILTER_DEFAULT);
  for (uint32_t i = 0; i < layout->counter_count; ++i) {
    amdf_gpu_counter_emit_register(
        encoder, amdf_gpu_counter_select_register(&layout->counters[i]),
        layout->counters[i].native_event);
  }
  amdf_gpu_counter_emit_register(encoder, AMDF_GPU_COUNTER_ENGINE_CONTROL,
                                 AMDF_GPU_COUNTER_STAGES);
  amdf_gpu_counter_emit_broadcast(encoder);
  // Queue state: without it every counter reads zero.
  amdf_gpu_counter_emit_queue_enable(encoder, 1);
  amdf_gpu_counter_emit_register(encoder, AMDF_GPU_COUNTER_CONTROL,
                                 AMDF_GPU_COUNTER_CONTROL_RESET);
  amdf_gpu_counter_emit_register(encoder, AMDF_GPU_COUNTER_CONTROL,
                                 AMDF_GPU_COUNTER_CONTROL_START);
  amdf_gpu_counter_emit_flush(encoder);
}

static void amdf_gpu_counter_emit_sample(
    amdf_gpu_counter_encoder_t* encoder,
    const amdf_gpu_counter_layout_t* layout, bool ending) {
  // Every wave launched before this point has finished and is counted.
  amdf_gpu_counter_emit_flush(encoder);
  amdf_gpu_counter_emit_register(encoder, AMDF_GPU_COUNTER_CONTROL,
                                 AMDF_GPU_COUNTER_CONTROL_SAMPLE);
  amdf_gpu_counter_emit_broadcast(encoder);
  amdf_gpu_counter_emit_flush(encoder);
  if (amdf_gpu_counter_generations[layout->native_target]
          .synchronizes_samples) {
    const uint32_t value = amdf_gpu_counter_synchronization_value(ending);
    for (uint32_t engine = 0; engine < layout->shader_engine_count; ++engine) {
      amdf_gpu_counter_emit_register(encoder, AMDF_GPU_COUNTER_GRAPHICS_INDEX,
                                     AMDF_GPU_COUNTER_ENGINE_INDEX(engine));
      amdf_gpu_counter_emit_register(encoder, AMDF_GPU_COUNTER_ENGINE_CONTROL,
                                     value);
      for (uint32_t i = 0; i < AMDF_GPU_COUNTER_SYNCHRONIZATION_READS; ++i) {
        amdf_gpu_counter_emit_copy(encoder, AMDF_GPU_COUNTER_ENGINE_CONTROL,
                                   8 * layout->value_count + 4 * engine);
      }
    }
  }
  if (amdf_gpu_counter_scope_count(layout,
                                   AMDF_GPU_COUNTER_SCOPE_SHADER_ENGINE)) {
    for (uint32_t engine = 0; engine < layout->shader_engine_count; ++engine) {
      amdf_gpu_counter_emit_register(encoder, AMDF_GPU_COUNTER_GRAPHICS_INDEX,
                                     AMDF_GPU_COUNTER_ENGINE_INDEX(engine));
      for (uint32_t i = 0; i < layout->counter_count; ++i) {
        const amdf_gpu_counter_selection_t* counter = &layout->counters[i];
        if (counter->scope != AMDF_GPU_COUNTER_SCOPE_SHADER_ENGINE) {
          continue;
        }
        const uint32_t result =
            AMDF_GPU_COUNTER_ENGINE_RESULT + 8 * counter->slot;
        const uint32_t byte_offset = 8 * (counter->value_offset + engine);
        amdf_gpu_counter_emit_copy(encoder, result, byte_offset);
        amdf_gpu_counter_emit_copy(encoder, result + 4, byte_offset + 4);
      }
    }
  }
  for (uint32_t j = 0; j < layout->processor_count; ++j) {
    const amdf_gpu_counter_processor_t processor = layout->processors[j];
    amdf_gpu_counter_emit_register(
        encoder, AMDF_GPU_COUNTER_GRAPHICS_INDEX,
        ((uint32_t)processor.shader_engine << 16) |
            ((uint32_t)processor.shader_array << 8) |
            ((uint32_t)processor.workgroup_processor << 2));
    for (uint32_t i = 0; i < layout->counter_count; ++i) {
      const amdf_gpu_counter_selection_t* counter = &layout->counters[i];
      if (counter->scope == AMDF_GPU_COUNTER_SCOPE_WORKGROUP_PROCESSOR) {
        amdf_gpu_counter_emit_copy(
            encoder, AMDF_GPU_COUNTER_PROCESSOR_RESULT + 8 * counter->slot,
            8 * (counter->value_offset + j));
      }
    }
  }
  amdf_gpu_counter_emit_broadcast(encoder);
}

static void amdf_gpu_counter_emit_stop(
    amdf_gpu_counter_encoder_t* encoder,
    const amdf_gpu_counter_layout_t* layout) {
  amdf_gpu_counter_emit_broadcast(encoder);
  amdf_gpu_counter_emit_register(encoder, AMDF_GPU_COUNTER_CONTROL,
                                 AMDF_GPU_COUNTER_CONTROL_STOP);
  amdf_gpu_counter_emit_flush(encoder);
  // This queue's later work counts for nobody.
  amdf_gpu_counter_emit_queue_enable(encoder, 0);
  // Reset defaults: the state the next collector expects to find.
  amdf_gpu_counter_emit_register(encoder, AMDF_GPU_COUNTER_CONTROL,
                                 AMDF_GPU_COUNTER_CONTROL_RESET);
  for (uint32_t i = 0; i < layout->counter_count; ++i) {
    amdf_gpu_counter_emit_register(
        encoder, amdf_gpu_counter_select_register(&layout->counters[i]),
        AMDF_GPU_COUNTER_SELECT_DEFAULT);
  }
  amdf_gpu_counter_emit_register(encoder, AMDF_GPU_COUNTER_PROCESSOR_CONTROL,
                                 0);
  amdf_gpu_counter_emit_register(encoder, AMDF_GPU_COUNTER_ENGINE_CONTROL, 0);
  amdf_gpu_counter_emit_register(encoder, AMDF_GPU_COUNTER_PROCESSOR_FILTER,
                                 AMDF_GPU_COUNTER_FILTER_DEFAULT);
  amdf_gpu_counter_emit_register(encoder, AMDF_GPU_COUNTER_ENGINE_FILTER,
                                 AMDF_GPU_COUNTER_FILTER_DEFAULT);
  amdf_gpu_counter_emit_broadcast(encoder);
}

static void amdf_gpu_counter_emit_sequence(
    amdf_gpu_counter_encoder_t* encoder,
    const amdf_gpu_counter_layout_t* layout,
    amdf_gpu_counter_sequence_t sequence) {
  switch (sequence) {
    case AMDF_GPU_COUNTER_SEQUENCE_START:
      amdf_gpu_counter_emit_start(encoder, layout);
      break;
    case AMDF_GPU_COUNTER_SEQUENCE_STOP:
      amdf_gpu_counter_emit_stop(encoder, layout);
      break;
    default:
      amdf_gpu_counter_emit_sample(
          encoder, layout, sequence == AMDF_GPU_COUNTER_SEQUENCE_SAMPLE_END);
      break;
  }
  amdf_assert(encoder->word_count == layout->sequences[sequence].word_count);
  amdf_assert(encoder->relocation_count ==
              layout->sequences[sequence].relocation_count);
}

amdf_status_t AMDF_CALL amdf_gpu_counter_layout_encode(
    const amdf_gpu_counter_layout_t* layout,
    amdf_gpu_counter_sequence_t sequence, uint64_t address,
    uint32_t word_capacity, uint32_t* out_words) {
  if (layout == NULL || out_words == NULL ||
      sequence >= AMDF_GPU_COUNTER_SEQUENCE_COUNT ||
      (sequence != AMDF_GPU_COUNTER_SEQUENCE_STOP &&
       (address & (layout->address_alignment - 1)) != 0)) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  if (word_capacity < layout->sequences[sequence].word_count) {
    return amdf_make_api_status(AMDF_STATUS_CODE_BUFFER_TOO_SMALL);
  }
  amdf_gpu_counter_encoder_t encoder = {.words = out_words, .address = address};
  amdf_gpu_counter_emit_sequence(&encoder, layout, sequence);
  return AMDF_STATUS_OK;
}

amdf_status_t AMDF_CALL amdf_gpu_counter_layout_query_relocations(
    const amdf_gpu_counter_layout_t* layout,
    amdf_gpu_counter_sequence_t sequence, uint32_t capacity,
    amdf_gpu_counter_relocation_t* out_relocations) {
  if (layout == NULL || sequence >= AMDF_GPU_COUNTER_SEQUENCE_COUNT) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  const uint32_t count = layout->sequences[sequence].relocation_count;
  if (count == 0) {
    return AMDF_STATUS_OK;
  }
  if (capacity < count) {
    return amdf_make_api_status(AMDF_STATUS_CODE_BUFFER_TOO_SMALL);
  }
  if (out_relocations == NULL) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  amdf_gpu_counter_encoder_t encoder = {.relocations = out_relocations};
  amdf_gpu_counter_emit_sequence(&encoder, layout, sequence);
  return AMDF_STATUS_OK;
}

// Whether every engine had latched the results of one sample when they were
// read.
static bool amdf_gpu_counter_sample_is_synchronized(
    const amdf_gpu_counter_layout_t* layout, const void* sample, bool ending) {
  if (!amdf_gpu_counter_generations[layout->native_target]
           .synchronizes_samples) {
    return true;
  }
  for (uint32_t engine = 0; engine < layout->shader_engine_count; ++engine) {
    uint32_t value = 0;
    memcpy(&value,
           (const uint8_t*)sample + 8 * layout->value_count + 4 * engine,
           sizeof(value));
    if (value != amdf_gpu_counter_synchronization_value(ending)) {
      return false;
    }
  }
  return true;
}

amdf_status_t AMDF_CALL amdf_gpu_counter_layout_decode(
    const amdf_gpu_counter_layout_t* layout, const void* state,
    const void* begin_sample, const void* end_sample, uint32_t value_capacity,
    uint64_t* out_values, amdf_gpu_counter_decode_flags_t* out_flags) {
  if (layout == NULL || begin_sample == NULL || end_sample == NULL ||
      out_values == NULL || out_flags == NULL) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  if (value_capacity < layout->value_count) {
    return amdf_make_api_status(AMDF_STATUS_CODE_BUFFER_TOO_SMALL);
  }
  for (uint32_t i = 0; i < layout->counter_count; ++i) {
    const amdf_gpu_counter_selection_t* counter = &layout->counters[i];
    for (uint32_t j = 0; j < counter->value_count; ++j) {
      const uint32_t ordinal = counter->value_offset + j;
      uint32_t begin[2];
      uint32_t end[2];
      memcpy(begin, (const uint8_t*)begin_sample + 8 * ordinal, sizeof(begin));
      memcpy(end, (const uint8_t*)end_sample + 8 * ordinal, sizeof(end));
      // Unsigned subtraction in the counter's own width absorbs one wrap. No
      // sequence writes the high half of a 32-bit value.
      out_values[ordinal] =
          counter->scope == AMDF_GPU_COUNTER_SCOPE_SHADER_ENGINE
              ? (end[0] | ((uint64_t)end[1] << 32)) -
                    (begin[0] | ((uint64_t)begin[1] << 32))
              : (uint32_t)(end[0] - begin[0]);
    }
  }
  amdf_gpu_counter_decode_flags_t flags = 0;
  if (state != NULL) {
    uint32_t words[AMDF_GPU_COUNTER_STATE_WORD_COUNT];
    memcpy(words, state, sizeof(words));
    if (words[0] != AMDF_GPU_COUNTER_CONTROL_RESET || words[1] != 0 ||
        words[2] != AMDF_GPU_COUNTER_SELECT_DEFAULT) {
      flags |= AMDF_GPU_COUNTER_DECODE_FLAG_FOREIGN_STATE;
    }
  }
  if (!amdf_gpu_counter_sample_is_synchronized(layout, begin_sample, false) ||
      !amdf_gpu_counter_sample_is_synchronized(layout, end_sample, true)) {
    flags |= AMDF_GPU_COUNTER_DECODE_FLAG_UNSYNCHRONIZED;
  }
  *out_flags = flags;
  return AMDF_STATUS_OK;
}
