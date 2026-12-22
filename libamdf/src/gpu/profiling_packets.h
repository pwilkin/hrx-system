// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// PM4 packets shared by the counter and trace sequences.

#ifndef AMDF_SRC_GPU_PROFILING_PACKETS_H_
#define AMDF_SRC_GPU_PROFILING_PACKETS_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Packet lengths in DWORDs.
enum {
  AMDF_GPU_PROFILING_EVENT_WORDS = 2,
  AMDF_GPU_PROFILING_REGISTER_WORDS = 3,
  AMDF_GPU_PROFILING_COPY_WORDS = 6,
  AMDF_GPU_PROFILING_WAIT_WORDS = 7,
  // A copy ends with its destination address pair.
  AMDF_GPU_PROFILING_COPY_ADDRESS_WORD = AMDF_GPU_PROFILING_COPY_WORDS - 2,
};

// EVENT_WRITE values.
enum { AMDF_GPU_PROFILING_EVENT_THREAD_TRACE_FINISH = 55 };
// CS_PARTIAL_FLUSH: later packets wait for earlier waves on this queue.
#define AMDF_GPU_PROFILING_EVENT_COMPUTE_FLUSH UINT32_C(0x80000407)

// GRBM_GFX_INDEX and its full-broadcast value.
#define AMDF_GPU_PROFILING_GRAPHICS_INDEX UINT32_C(0x30800)
#define AMDF_GPU_PROFILING_BROADCAST UINT32_C(0xe0000000)

// WAIT_REG_MEM comparison functions.
enum {
  AMDF_GPU_PROFILING_WAIT_EQUAL = 3,
  AMDF_GPU_PROFILING_WAIT_NOT_EQUAL = 4,
};

// EVENT_WRITE.
static inline void amdf_gpu_profiling_pack_event(
    uint32_t event, uint32_t out_words[AMDF_GPU_PROFILING_EVENT_WORDS]) {
  out_words[0] = UINT32_C(0xc0004600);
  out_words[1] = event;
}

// SET_UCONFIG_REG of the register at one byte address.
static inline void amdf_gpu_profiling_pack_register(
    uint32_t register_address, uint32_t value,
    uint32_t out_words[AMDF_GPU_PROFILING_REGISTER_WORDS]) {
  out_words[0] = UINT32_C(0xc0017900);
  out_words[1] = (register_address - 0x30000) >> 2;
  out_words[2] = value;
}

// SET_SH_REG of the compute register at one byte address, for this queue only.
static inline void amdf_gpu_profiling_pack_queue_register(
    uint32_t register_address, uint32_t value,
    uint32_t out_words[AMDF_GPU_PROFILING_REGISTER_WORDS]) {
  out_words[0] = UINT32_C(0xc0017602);
  out_words[1] = (register_address - 0xb000) >> 2;
  out_words[2] = value;
}

// Bits of a register copy's control word.
enum {
  // Copies the register at the next address to the next DWORD as well.
  AMDF_GPU_PROFILING_COPY_PAIR = 1 << 16,
  // Holds back later packets until the memory write is confirmed.
  AMDF_GPU_PROFILING_COPY_CONFIRMED = 1 << 20,
};

// 32-bit COPY_DATA from a memory-mapped register through TC/L2.
static inline void amdf_gpu_profiling_pack_register_copy(
    uint32_t register_address, uint64_t target_address, uint32_t flags,
    uint32_t out_words[AMDF_GPU_PROFILING_COPY_WORDS]) {
  out_words[0] = UINT32_C(0xc0044000);
  out_words[1] = (2u << 8) | flags;
  out_words[2] = register_address >> 2;
  out_words[3] = 0;
  out_words[4] = (uint32_t)target_address;
  out_words[5] = (uint32_t)(target_address >> 32);
}

// Confirmed 32-bit COPY_DATA from a performance register through TC/L2.
static inline void amdf_gpu_profiling_pack_copy(
    uint32_t register_address, uint64_t target_address,
    uint32_t out_words[AMDF_GPU_PROFILING_COPY_WORDS]) {
  out_words[0] = UINT32_C(0xc0044000);
  out_words[1] = 4u | (2u << 8) | (1u << 20);
  out_words[2] = register_address >> 2;
  out_words[3] = 0;
  out_words[4] = (uint32_t)target_address;
  out_words[5] = (uint32_t)(target_address >> 32);
}

// WAIT_REG_MEM until the masked register compares as requested with a value.
static inline void amdf_gpu_profiling_pack_wait(
    uint32_t register_address, uint32_t comparison, uint32_t value,
    uint32_t mask, uint32_t out_words[AMDF_GPU_PROFILING_WAIT_WORDS]) {
  out_words[0] = UINT32_C(0xc0053c00);
  out_words[1] = comparison;
  out_words[2] = register_address >> 2;
  out_words[3] = 0;
  out_words[4] = value;
  out_words[5] = mask;
  out_words[6] = 4;
}

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // AMDF_SRC_GPU_PROFILING_PACKETS_H_
