#!/usr/bin/env python3
"""Time six invocations of the frozen resident program and real cached panel."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--evidence", type=Path, required=True)
    p.add_argument("--install", type=Path, required=True)
    p.add_argument("--columns", type=int, choices=(8192, 9216), default=9216)
    p.add_argument("--observe-pid", type=int, default=0)
    p.add_argument("variants", nargs="+", choices=("full", "weight4", "no_weight", "no_mma", "no_weight_no_mma", "input_once", "input_once_no_mma", "relay_once"))
    a = p.parse_args()
    a.scratch, a.evidence, a.install = [x.resolve() for x in (a.scratch, a.evidence, a.install)]
    a.evidence.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(a.scratch / "tmp")
    card = json.loads((a.install / "model.json").read_text())
    panel = a.install / card["variants"]["gguf"]["services"]["chat"]["parameters"]["resident"]["files"][0]["path"]
    assert panel.stat().st_size == 6878658560
    commands = []
    def observe():
        record = {"time_ns": time.time_ns(), "pid": a.observe_pid}
        try:
            fields = Path(f"/proc/{a.observe_pid}/stat").read_text().split(") ", 1)[1].split()
            record.update(state=fields[0], ticks=int(fields[11]) + int(fields[12]), start=fields[19])
        except FileNotFoundError:
            record["absent"] = True
        return record
    for number, name in enumerate(a.variants):
        cmd = [str(a.scratch / "resident-run"), str(a.scratch / f"{name}.xdna"),
               "--device=xdna://0?columns=8", "--workgroup-count=1,1,1", "--output-max-element-count=256",
               "--kernel-input-buffer=10485760xi8=1",
               f"--kernel-input-buffer=3439329280xi8=@{panel}",
               f"--kernel-input-buffer=3439329280xi8=+{panel}",
               "--kernel-input-buffer=42991616xi32=0",
               f"--kernel-input-buffer=48xi32=@{a.scratch}/request-{a.columns}.bin",
               "--kernel-input-buffer=256xi32=0"]
        label = f"{number:02d}-{name}-n{a.columns}"
        print(label, flush=True)
        before = observe()
        with (a.evidence / f"{label}.log").open("w") as log:
            result = subprocess.run(cmd, stdout=log, stderr=log, timeout=240)
        log_text = (a.evidence / f"{label}.log").read_text()
        response_line = log_text.split("binding[5]: hal.buffer_view\n")[-1].strip()
        response_ok = response_line.startswith("256xi32=") and [int(x) for x in response_line[8:].split()] == [256 if i % 16 == 0 else 0 for i in range(256)]
        commands.append({"variant": name, "columns": a.columns, "command": cmd, "returncode": result.returncode,
                         "external_cpu_before": before, "external_cpu_after": observe(), "terminal_responses_ok": response_ok})
        (a.evidence / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
        print(f"{label} exit={result.returncode}", flush=True)
        if result.returncode or not response_ok:
            raise SystemExit(result.returncode or 1)


if __name__ == "__main__":
    main()
