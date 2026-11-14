#include <time.h>

static int64_t panel_gate_now(void) {
  struct timespec now;
  clock_gettime(CLOCK_MONOTONIC_RAW, &now);
  return (int64_t)now.tv_sec * 1000000000 + now.tv_nsec;
}

int loom_run_main(int argc, char** argv,
                 const loom_run_configuration_t* configuration) {
  (void)configuration;
  iree_flags_parse_checked(IREE_FLAGS_PARSE_MODE_DEFAULT, &argc, &argv);
  if (argc != 2) return 2;
  const iree_allocator_t allocator = iree_allocator_system();
  loom_run_hal_runtime_t runtime = {0};
  loom_run_hal_runtime_options_t runtime_options;
  loom_run_hal_runtime_options_initialize(IREE_SV("xdna"), &runtime_options);
  iree_status_t status = loom_run_hal_runtime_initialize(
      &runtime_options, allocator, &runtime);
  iree_io_file_contents_t* contents = NULL;
  loom_run_hal_prepared_candidate_t candidate = {0};
  loom_run_hal_invocation_plan_t plan = {0};
  loom_run_hal_dispatch_batch_t batch = {0};
  loom_run_hal_invocation_result_t result = {0};
  loom_run_hal_invocation_result_initialize(allocator, &result);
  if (iree_status_is_ok(status)) {
    status = loom_tooling_read_input_file(iree_make_cstring_view(argv[1]),
                                          allocator, &contents);
  }
  if (iree_status_is_ok(status)) {
    const iree_hal_device_executable_spec_t* spec =
        iree_hal_device_spec_executables(iree_hal_device_spec(runtime.device));
    const iree_hal_executable_target_t* target = NULL;
    for (iree_host_size_t i = 0; i < spec->target_count; ++i) {
      if (iree_string_view_equal(spec->targets[i].family, IREE_SV("xdna"))) {
        target = &spec->targets[i];
        break;
      }
    }
    if (!target) {
      status = iree_make_status(IREE_STATUS_NOT_FOUND, "no XDNA target");
    } else {
      iree_hal_executable_load_params_t load;
      iree_hal_executable_load_params_initialize(&load);
      load.executable_data = contents->const_buffer;
      status = iree_hal_executable_load(
          iree_hal_queue_family(runtime.dispatch_queue), target, &load,
          &candidate.executable);
    }
  }
  loom_run_hal_invocation_options_t options;
  loom_run_hal_invocation_options_initialize(&options);
  options.function_name = IREE_SV("ffn_i8");
  options.workgroup_count[0] = options.workgroup_count[1] =
      options.workgroup_count[2] = 1;
  const loom_run_hal_binding_specs_t bindings = {
      .values = loom_run_hal_flags.binding_specs,
      .count = loom_run_hal_flags.binding_count,
  };
  const loom_run_hal_binding_specs_t expected = {0};
  if (iree_status_is_ok(status)) {
    status = loom_run_hal_invocation_plan_prepare_from_specs(
        &runtime, &options, &bindings, &expected, 256, allocator, &plan);
  }
  loom_run_hal_dispatch_batch_options_t batch_options;
  loom_run_hal_dispatch_batch_options_initialize(&batch_options);
  if (iree_status_is_ok(status)) {
    status = loom_run_hal_dispatch_batch_prepare(
        &runtime, &candidate, &plan, &batch_options, allocator, &batch);
  }
  for (int trial = 0; trial < 6 && iree_status_is_ok(status); ++trial) {
    const int64_t begin = panel_gate_now();
    status = loom_run_hal_dispatch_batch_execute(&runtime, &batch);
    const int64_t end = panel_gate_now();
    fprintf(stderr, "PANEL_GATE trial=%d elapsed_ns=%lld ok=%d\n", trial,
            (long long)(end - begin), (int)iree_status_is_ok(status));
    fflush(stderr);
  }
  if (iree_status_is_ok(status)) {
    status = loom_run_hal_dispatch_batch_collect_results(
        &runtime, &plan, &batch, allocator, &result);
  }
  if (iree_status_is_ok(status)) {
    status = loom_tooling_write_stdout(iree_string_builder_view(&result.output));
  }
  int exit_code = 0;
  if (!iree_status_is_ok(status)) {
    iree_status_fprint(stderr, status);
    iree_status_free(status);
    exit_code = 1;
  }
  loom_run_hal_invocation_result_deinitialize(&result);
  loom_run_hal_dispatch_batch_deinitialize(&batch);
  loom_run_hal_invocation_plan_deinitialize(&plan);
  loom_run_hal_prepared_candidate_deinitialize(&candidate);
  iree_io_file_contents_free(contents);
  loom_run_hal_runtime_deinitialize(&runtime);
  return exit_code;
}
