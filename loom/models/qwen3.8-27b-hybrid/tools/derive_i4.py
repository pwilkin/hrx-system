#!/usr/bin/env python3
"""Exercise native i4-k derivation and record the unsupported consumer boundary.

This is a format/provider test, not a 4-bit serving benchmark. Stop the endpoint
first, and restart the normal installation after this command completes.
"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

import manage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-install", type=Path, default=manage.BASE / ".local/install"
    )
    parser.add_argument("--install", type=Path, default=manage.BASE / ".local/i4-study")
    parser.add_argument(
        "--binary", type=Path, default=manage.BASE / ".local/bin/loom-serve"
    )
    parser.add_argument("--url", default="http://127.0.0.1:8082")
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args()
    args.install = args.install.absolute()
    args.source_install = args.source_install.absolute()
    args.binary = args.binary.absolute()
    args.install.mkdir(parents=True, exist_ok=True)
    for name in (
        "program",
        "parameter",
        "deployment.json",
        "devices.json",
        "tokenizer.json",
        "weights.loom",
        "info.json",
        "llm_config.json",
    ):
        manage.link(args.source_install / name, args.install / name)
    card = json.loads((args.source_install / "model.json").read_text())
    params = card["variants"]["gguf"]["services"]["chat"]["parameters"]
    source = params["resident"]["files"][0]["transform"]["source"]
    gguf = manage.Gguf(args.install / source)
    qmap = []
    for layer in range(64):
        for role in ("gate", "up"):
            name = f"blk.{layer}.ffn_{role}.weight"
            shape, kind, _ = gguf.tensors[name]
            qmap.append({"name": name, "shape": shape, "type": kind})
    material = {
        "columns": 10496,
        "gguf_sha256": manage.digest(args.install / source),
        "k": 5120,
        "kernel_version": "resident-q4-k-affine-k32-v1",
        "layers": 64,
        "layout_version": "n128-k256-metadata16-nfrag-kfrag-k8-n8-v1",
        "quant_type_map": qmap,
        "recipe_version": "q4-k-byte-preserving-mixed-v1",
    }
    key = manage.hashlib.sha256(
        json.dumps(material, separators=(",", ":")).encode()
    ).hexdigest()
    cache = "parameter/derived-cache-i4k"
    for scope, output, filename in (
        ("resident", "packed-tensors", "panels_gu.i4k"),
        ("npu", "tensor-map", "tensor_map.u64"),
    ):
        params[scope] = {
            "files": [
                {
                    "path": f"{cache}/{key}/{filename}",
                    "format": "raw",
                    "transform": {
                        "kind": "i4-k-panel",
                        "version": 1,
                        "source": source,
                        "layout": "n128-k256-v1",
                        "cache": cache,
                        "output": output,
                        "kernel_version": material["kernel_version"],
                    },
                }
            ]
        }
    manage.atomic_json(args.install / "model.json", card)
    os.environ["LOOM_I4_VERIFY"] = "1"
    os.environ["TMPDIR"] = str(manage.BASE / ".local/tmp")
    try:
        consumer_error = None
        try:
            manage.start(args)
        except RuntimeError as error:
            consumer_error = str(error)
            failure = json.loads(consumer_error)["loom"]["error"]["message"]
            if failure != "no parameter found in index with key 'resident_half0'":
                raise
        if consumer_error is None:
            raise RuntimeError(
                "Unexpected ready model: inspect which parameters its consumer uses"
            )
        payload = args.install / cache / key / "panels_gu.i4k"
        receipt = json.loads((payload.parent / "cache.json").read_text())
        if not receipt.get("complete"):
            raise RuntimeError("Native derivation did not publish a complete receipt")
        result = {
            "purpose": "native format derivation only; no qualified i4 consumer",
            "consumer_error": consumer_error,
            "content_key": key,
            "panel_bytes": payload.stat().st_size,
            "panel_bpw": payload.stat().st_size * 8 / (128 * 10496 * 5120),
            "quant_types": dict(Counter(t["type"] for t in qmap)),
            "payload": str(payload.resolve()),
            "source": str((args.install / source).resolve()),
        }
        manage.atomic_json(args.install / "derivation.json", result)
        print(json.dumps(result, indent=2))
    finally:
        manage.stop(args)


if __name__ == "__main__":
    main()
