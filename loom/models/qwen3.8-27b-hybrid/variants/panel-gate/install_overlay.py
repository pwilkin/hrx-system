#!/usr/bin/env python3
"""Create a separate deployment referencing the durable installed assets."""

import argparse
import json
from pathlib import Path
import shutil


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resident", type=Path)
    p.add_argument("--draft-depth", type=int)
    a = p.parse_args()
    source, output = a.source.resolve(), a.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for item in source.rglob("*"):
        relative = item.relative_to(source)
        if relative.parts[0] in ("server.pid", "serve.log", "ready.json"):
            continue
        target = output / relative
        if item.is_dir():
            target.mkdir(exist_ok=True)
        elif relative.as_posix() in ("model.json", "model.json.lock"):
            shutil.copyfile(item, target)
        else:
            target.symlink_to(item.resolve())
    if a.resident:
        target = output / "program/resident_ffn.loom"
        target.unlink()
        target.symlink_to(a.resident.resolve())
    if a.draft_depth is not None:
        path = output / "model.json"
        card = json.loads(path.read_text())
        card["presets"]["chat"]["execution"]["draft_depth"] = a.draft_depth
        path.write_text(json.dumps(card, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
