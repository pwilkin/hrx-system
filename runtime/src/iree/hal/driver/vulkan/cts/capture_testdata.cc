// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// SPIR-V executable of the capture CTS, registered with the Vulkan backends
// under the name the suite loads.

#include "iree/hal/api.h"
#include "iree/hal/cts/util/registry.h"
#include "iree/hal/driver/vulkan/cts/testdata/command_buffer_dispatch_multi_workgroup_test_c.h"

namespace iree::hal::cts {

static iree_const_byte_span_t GetCaptureExecutableData(
    iree_string_view_t file_name) {
  if (!iree_string_view_equal(
          file_name,
          IREE_SV("command_buffer_dispatch_multi_workgroup_test.bin"))) {
    return iree_const_byte_span_empty();
  }
  const iree_file_toc_t* module =
      iree_hal_vulkan_cts_dispatch_multi_workgroup_spv_create();
  return iree_make_const_byte_span(module->data, module->size);
}

static bool capture_testdata_registered_ = [] {
  for (const char* backend_name : {"vulkan", "vulkan_replay_cache"}) {
    CtsRegistry::RegisterExecutableTarget(
        backend_name,
        {"spirv", "spirv", "vulkan1.3+bda", GetCaptureExecutableData});
  }
  return true;
}();

}  // namespace iree::hal::cts
