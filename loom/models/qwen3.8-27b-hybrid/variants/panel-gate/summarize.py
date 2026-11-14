#!/usr/bin/env python3
"""Summarize completed diagnostic logs; never run during a timing block."""

import argparse
import json
import os
from pathlib import Path
import re
import statistics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    a = p.parse_args()
    result = {"resident": {}, "served": {}}
    for columns in (9216, 8192):
        directory = a.evidence / f"final-n{columns}"
        rows = []
        for command in json.loads((directory / "commands.json").read_text()):
            assert command["returncode"] == 0
            assert command["terminal_responses_ok"]
        for path in sorted(directory.glob("[0-9][0-9]-*.log")):
            text = path.read_text()
            trials = [(int(n), int(t), int(ok)) for n, t, ok in re.findall(
                r"PANEL_GATE trial=(\d+) elapsed_ns=(\d+) ok=(\d+)", text)]
            assert len(trials) == 6 and all(ok for _, _, ok in trials), path
            response = text.split("binding[5]: hal.buffer_view\n")[1].strip()
            assert response.startswith("256xi32=")
            assert [int(x) for x in response[8:].split()] == [256 if i % 16 == 0 else 0 for i in range(256)], path
            seconds = [ns / 1e9 for trial, ns, _ in trials if trial != 0]
            rows.append({"file": str(path), "variant": path.name[3:].split("-n")[0],
                         "seconds": seconds, "median_s": statistics.median(seconds),
                         "min_s": min(seconds), "max_s": max(seconds), "terminal_responses_ok": True})
        full = [t for row in rows if row["variant"] == "full" for t in row["seconds"]]
        baseline = statistics.median(full)
        for row in rows:
            row["time_saved_percent"] = 100 * (1 - row["median_s"] / baseline)
        result["resident"][str(columns)] = {"baseline_s": baseline, "rows": rows}
    for command in json.loads((a.evidence / "served-aba/commands.json").read_text()):
        assert command["returncode"] == 0
    for name in ("int8-A1", "weight4-B", "int8-A2"):
        result["served"][name] = json.loads((a.evidence / "served-aba" / (name + ".json")).read_text())
        samples = [json.loads(line) for line in (a.evidence / "served-aba" / (name + "-cpu.jsonl")).read_text().splitlines()]
        active = [row for row in samples if "ticks" in row]
        result["served"][name]["external_cpu_observations"] = len(samples)
        result["served"][name]["external_cpu_samples"] = len(active)
        result["served"][name]["external_cpu_absent_samples"] = sum(bool(row.get("absent")) for row in samples)
        if len(active) > 1:
            begin, end = active[0], active[-1]
            result["served"][name]["external_cpu_average_cores"] = (
                (end["ticks"] - begin["ticks"]) / os.sysconf("SC_CLK_TCK") /
                ((end["time_ns"] - begin["time_ns"]) / 1e9))
    result["panel_bytes"] = {"int8": 6878658560, "i4k": 4131645440,
                             "saving": 6878658560 - 4131645440}
    result["traffic_9216_bytes"] = {
        "weights": 256 * 2 * 36 * 40 * 16384,
        "activations": 256 * 16 * 36 * 40 * 8192,
        "relay_payload": 256 * 14 * 36 * 40 * 16384,
        "output": 256 * 16 * 36 * 65536}
    result["traffic_note"] = "Calculated from executed loop geometry, not hardware byte counters; relay payload is read and written."
    output = a.evidence / "summary.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    for width, group in result["resident"].items():
        print("N", width, "baseline", group["baseline_s"])
        for row in group["rows"]:
            print(row["variant"], "median", row["median_s"], "range", row["min_s"], row["max_s"], "saved_pct", row["time_saved_percent"])
    for name, row in result["served"].items():
        print(name, "prefill", row["prefill_tps_trials"], "decode", row["decode_tps_median"], "ttft", row["decode_ttft_median_s"], "external_cores", row.get("external_cpu_average_cores"))


if __name__ == "__main__":
    main()
