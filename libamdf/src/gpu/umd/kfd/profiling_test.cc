// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/gpu/umd/profiling.h"

#include <drm/amdgpu_drm.h>

#include <cerrno>
#include <cstdarg>
#include <cstring>
#include <vector>

#include "gtest/gtest.h"
#include "libamdf/src/gpu/umd/kfd/device.h"

namespace {

struct NativeState {
  // Device record returned by the topology query.
  drm_amdgpu_info_device info = {};
  // Error of the topology query, or zero.
  int info_error = 0;
  // Errors of the three context operations, or zero.
  int allocate_error = 0;
  int request_error = 0;
  int free_error = 0;
  // Live DRM contexts.
  std::vector<uint32_t> contexts;
  // Context holding the stable state, or zero.
  uint32_t stable_context = 0;
};
thread_local NativeState* native_state = nullptr;

int Fail(int error) {
  errno = error;
  return -1;
}

int ContextOperation(drm_amdgpu_ctx* context) {
  switch (context->in.op) {
    case AMDGPU_CTX_OP_ALLOC_CTX: {
      if (native_state->allocate_error) {
        return Fail(native_state->allocate_error);
      }
      const uint32_t id = 41;
      native_state->contexts.push_back(id);
      *context = {};
      context->out.alloc.ctx_id = id;
      return 0;
    }
    case AMDGPU_CTX_OP_SET_STABLE_PSTATE:
      EXPECT_EQ(context->in.ctx_id, 41u);
      EXPECT_EQ(context->in.flags, uint32_t{AMDGPU_CTX_STABLE_PSTATE_STANDARD});
      if (native_state->request_error) {
        return Fail(native_state->request_error);
      }
      native_state->stable_context = context->in.ctx_id;
      return 0;
    case AMDGPU_CTX_OP_FREE_CTX:
      EXPECT_EQ(context->in.ctx_id, 41u);
      if (native_state->free_error) {
        return Fail(native_state->free_error);
      }
      native_state->contexts.clear();
      native_state->stable_context = 0;
      return 0;
    default:
      ADD_FAILURE() << "unexpected context operation " << context->in.op;
      return Fail(EINVAL);
  }
}

}  // namespace

extern "C" int __real_ioctl(int descriptor, unsigned long request, ...);
extern "C" int __wrap_ioctl(int descriptor, unsigned long request, ...) {
  va_list arguments;
  va_start(arguments, request);
  auto* argument = va_arg(arguments, void*);
  va_end(arguments);
  if (native_state == nullptr) {
    return __real_ioctl(descriptor, request, argument);
  }
  EXPECT_EQ(descriptor, 23);
  if (request == DRM_IOCTL_AMDGPU_CTX) {
    return ContextOperation(static_cast<drm_amdgpu_ctx*>(argument));
  }
  EXPECT_EQ(request, DRM_IOCTL_AMDGPU_INFO);
  if (native_state->info_error) {
    return Fail(native_state->info_error);
  }
  auto* query = static_cast<drm_amdgpu_info*>(argument);
  EXPECT_EQ(query->query, AMDGPU_INFO_DEV_INFO);
  EXPECT_EQ(query->return_size, sizeof(native_state->info));
  std::memcpy(reinterpret_cast<void*>(query->return_pointer),
              &native_state->info, sizeof(native_state->info));
  return 0;
}

namespace {

class KfdProfilingTest : public ::testing::Test {
 protected:
  void SetUp() override {
    native_state = &native_;
    device_.render_descriptor = 23;
  }
  void TearDown() override { native_state = nullptr; }
  // Case-owned response at the native driver boundary.
  NativeState native_;
  // Borrowed render connection; no device construction is mocked.
  amdf_gpu_umd_device_t device_ = {};
};

TEST_F(KfdProfilingTest, UnfoldsMasksOfMoreThanFourEngines) {
  native_.info.num_shader_engines = 6;
  native_.info.num_shader_arrays_per_engine = 2;
  for (uint32_t i = 0; i < 4; ++i) {
    for (uint32_t j = 0; j < 4; ++j) {
      native_.info.cu_bitmap[i][j] = 0x100 * i + j + 1;
    }
  }
  amdf_gpu_umd_shader_topology_t topology = {};
  ASSERT_EQ(amdf_gpu_umd_device_query_shader_topology(&device_, &topology),
            AMDF_STATUS_OK);
  EXPECT_EQ(topology.shader_engine_count, 6u);
  EXPECT_EQ(topology.shader_array_count, 2u);
  EXPECT_EQ(topology.compute_unit_masks[3][1], 0x302u);
  EXPECT_EQ(topology.compute_unit_masks[4][0], 0x003u);
  EXPECT_EQ(topology.compute_unit_masks[5][1], 0x104u);
  EXPECT_EQ(topology.compute_unit_masks[6][0], 0u);
}

TEST_F(KfdProfilingTest, RefusesTopologyItCannotRepresent) {
  const auto expect_failure = [&](amdf_status_t expected) {
    amdf_gpu_umd_shader_topology_t topology;
    std::memset(&topology, 0x5a, sizeof(topology));
    const auto sentinel = topology;
    EXPECT_EQ(amdf_gpu_umd_device_query_shader_topology(&device_, &topology),
              expected);
    EXPECT_EQ(std::memcmp(&topology, &sentinel, sizeof(topology)), 0);
  };
  const auto unsupported = amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  native_.info.num_shader_arrays_per_engine = 2;
  expect_failure(unsupported);
  native_.info.num_shader_engines = 9;
  expect_failure(unsupported);
  native_.info.num_shader_engines = 2;
  native_.info.num_shader_arrays_per_engine = 3;
  expect_failure(unsupported);
  native_.info_error = EIO;
  expect_failure(amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EIO));
}

TEST_F(KfdProfilingTest, LeaseHoldsTheStateUntilItsContextIsFreed) {
  amdf_gpu_umd_clock_lease_t lease = {};
  ASSERT_EQ(amdf_gpu_umd_clock_lease_acquire(&device_, &lease), AMDF_STATUS_OK);
  EXPECT_EQ(lease.context_id, 41u);
  EXPECT_EQ(native_.stable_context, 41u);
  native_.free_error = EINTR;
  EXPECT_EQ(amdf_gpu_umd_clock_lease_release(&device_, &lease),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EINTR));
  EXPECT_EQ(native_.stable_context, 41u);
  native_.free_error = 0;
  EXPECT_EQ(amdf_gpu_umd_clock_lease_release(&device_, &lease), AMDF_STATUS_OK);
  EXPECT_EQ(native_.stable_context, 0u);
  EXPECT_TRUE(native_.contexts.empty());
}

TEST_F(KfdProfilingTest, RefusedRequestLeavesNoContext) {
  amdf_gpu_umd_clock_lease_t lease = {7};
  native_.allocate_error = ENOMEM;
  EXPECT_EQ(amdf_gpu_umd_clock_lease_acquire(&device_, &lease),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, ENOMEM));
  native_.allocate_error = 0;
  // Another holder of the stable state.
  native_.request_error = EBUSY;
  EXPECT_EQ(amdf_gpu_umd_clock_lease_acquire(&device_, &lease),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EBUSY));
  EXPECT_EQ(lease.context_id, 7u);
  EXPECT_TRUE(native_.contexts.empty());
}

}  // namespace
