# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Counts one-workitem dispatches with both counter paths of loom-benchmark."""

import argparse
import json
import subprocess
import sys
import tempfile
import unittest

_BATCH_SIZE = 4


class BenchmarkCountersTest(unittest.TestCase):
    def benchmark(self, name, *arguments):
        """Returns the result rows, or skips if the device has no counters."""
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [
                    _ARGS.benchmark,
                    _ARGS.source,
                    "--device=amdgpu",
                    f"--benchmark={name}",
                    "--measure=dispatch_complete",
                    f"--batch-size={_BATCH_SIZE}",
                    "--iterations=1",
                    "--warmup-iterations=0",
                    "--min-time-ms=0",
                    "--warmup-time-ms=0",
                    "--max-batches=1",
                    f"--file-output-root={directory}",
                    "--output-format=jsonl",
                    *arguments,
                ],
                capture_output=True,
                text=True,
            )
        if result.returncode and "UNIMPLEMENTED" in result.stderr + result.stdout:
            self.skipTest("the device has no counters")
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        return [json.loads(line) for line in result.stdout.splitlines()]

    def check(self, name, dispatches_per_operation):
        dispatches = _BATCH_SIZE * dispatches_per_operation
        with self.subTest(benchmark=name, path="capture"):
            rows = self.benchmark(name, "--capture-counter=subgroups")
            [capture] = [
                row["benchmark_result"]["counter_capture"]
                for row in rows
                if row["row"] == "benchmark"
            ]
            self.assertEqual(capture["physical_dispatch_count"], dispatches)
            [counter] = capture["counters"]
            self.assertEqual(counter["metric"], "subgroups")
            self.assertEqual(counter["total"], dispatches)
        with self.subTest(benchmark=name, path="session"):
            rows = self.benchmark(
                name,
                "--profile-final-batch=true",
                "--profile-data=dispatch-events,counters,executable-metadata",
                "--profile-counter=subgroups",
            )
            groups = [
                row["counter"]
                for row in rows
                if row["row"] == "profile_counter"
                and row["counter"]["type"] == "counter_group"
            ]
            self.assertEqual(sum(group["samples"] for group in groups), dispatches)
            self.assertEqual(sum(group["sum"] for group in groups), dispatches)

    def test_repeated_dispatch(self):
        self.check("@single_baseline", dispatches_per_operation=1)

    def test_dispatch_sequence(self):
        self.check("@sequence_baseline", dispatches_per_operation=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("benchmark")
    parser.add_argument("source")
    _ARGS, remaining = parser.parse_known_args()
    unittest.main(argv=[sys.argv[0], *remaining])
