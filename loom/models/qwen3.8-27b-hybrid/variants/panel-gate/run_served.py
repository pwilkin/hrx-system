#!/usr/bin/env python3
"""Run a served A/B/A traffic control, restoring the durable int8 deployment."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--overlay", type=Path, required=True)
    p.add_argument("--evidence", type=Path, required=True)
    p.add_argument("--observe-pid", type=int, default=0)
    a = p.parse_args()
    a.base, a.overlay, a.evidence = [x.resolve() for x in (a.base, a.overlay, a.evidence)]
    a.evidence.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(a.base / ".local/tmp")
    original = a.base / ".local/install"
    python = "/home/ilintar/venv/bin/python"
    bench = a.evidence / "bench.py"
    shutil.copyfile(a.base / "tools/bench.py", bench)
    commands = []
    def run(command, name, timeout=960):
        print(name, flush=True)
        with (a.evidence / (name + ".log")).open("w") as log:
            result = subprocess.run(command, stdout=log, stderr=log, timeout=timeout)
        commands.append({"label": name, "command": command, "returncode": result.returncode})
        (a.evidence / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
        if result.returncode:
            raise RuntimeError(f"{name} failed: {result.returncode}")
    def manage(install, action, name):
        run([python, str(a.base / "tools/manage.py"), "--install", str(install),
             "--binary", str(a.base / ".local/bin/loom-serve"), action], name)
    def measure(name):
        stop = threading.Event()
        def observe():
            with (a.evidence / (name + "-cpu.jsonl")).open("w") as log:
                while not stop.is_set():
                    row = {"time_ns": time.time_ns(), "pid": a.observe_pid}
                    try:
                        stat = Path(f"/proc/{a.observe_pid}/stat").read_text().split(") ", 1)[1].split()
                        row.update(state=stat[0], ticks=int(stat[11]) + int(stat[12]), start=stat[19])
                    except FileNotFoundError:
                        row["absent"] = True
                    log.write(json.dumps(row) + "\n"); log.flush()
                    stop.wait(1)
        thread = threading.Thread(target=observe)
        thread.start()
        try:
            run([python, str(bench), "--url", "http://127.0.0.1:8082", "--trials", "3",
                 "--decode-tokens", "128", "--prefill-tokens", "16384", "--label", name,
                 "--out", str(a.evidence / (name + ".json"))], name)
        finally:
            stop.set(); thread.join()
    active = original
    try:
        measure("int8-A1")
        manage(original, "stop", "stop-A1")
        active = a.overlay
        manage(a.overlay, "start", "start-B")
        measure("weight4-B")
        manage(a.overlay, "stop", "stop-B")
        active = original
        manage(original, "start", "start-A2")
        measure("int8-A2")
    finally:
        if active != original:
            manage(active, "stop", "emergency-stop")
            manage(original, "start", "restore-original")


if __name__ == "__main__":
    main()
