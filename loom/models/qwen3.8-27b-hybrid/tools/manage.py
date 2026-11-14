#!/usr/bin/env python3
"""Install pinned inputs, re-key the native panel, and manage a local server."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time
import urllib.request

from quantstudy import Gguf

BASE = Path(__file__).resolve().parent.parent


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(16 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".new")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


def link(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink() and destination.resolve() == source.resolve():
        return
    if destination.exists() or destination.is_symlink():
        raise RuntimeError(f"Refusing to replace existing input {destination}")
    destination.symlink_to(source.resolve())


def install(args):
    from huggingface_hub import hf_hub_download

    args.install.mkdir(parents=True, exist_ok=True)
    card = json.loads((BASE / "model.json").read_text())
    lock = json.loads((BASE / "model.json.lock").read_text())
    for entry in lock["files"]:
        origin = entry["origin"]
        if not origin.startswith("@"):
            continue
        group, filename = origin[1:].split("/", 1)
        spec = card["origins"][group]
        if group == "document":
            match = re.fullmatch(r"https://huggingface.co/(.+)/resolve/([^/]+)/", spec["url"])
            repository, revision = match.groups()
            override = args.tokenizer
        else:
            repository, revision = spec["repository"], spec["revision"]
            override = args.drafter if group == "drafter" else (
                args.vision if filename.startswith("mmproj") else args.checkpoint)
        source = Path(override) if override else Path(hf_hub_download(
            repository, filename, revision=revision, cache_dir=args.hf_cache,
            local_files_only=args.offline))
        if source.stat().st_size != entry["size"] or digest(source) != entry["sha256"]:
            raise RuntimeError(f"Pinned size/hash mismatch: {source}")
        destination = args.install / (filename if group == "document" else "parameter/" + filename)
        link(source, destination)
        print(f"verified {destination} -> {source.resolve()}", flush=True)
    for name in ("deployment.json", "devices.json", "info.json", "llm_config.json", "weights.loom"):
        link(BASE / name, args.install / name)
    for source in (BASE / "program").glob("*.loom"):
        if args.abi == "current" and source.name in ("service.loom", "control.loom"):
            source = BASE / "variants/current" / source.name
        link(source, args.install / "program" / source.name)
    for name in ("model.json", "model.json.lock"):
        destination = args.install / name
        if not destination.exists():
            shutil.copyfile(BASE / name, destination)
    rekey(args)


def rekey(args):
    path = args.install / "model.json"
    card = json.loads(path.read_text())
    params = card["variants"]["gguf"]["services"]["chat"]["parameters"]
    source = args.install / params["resident"]["files"][0]["transform"]["source"]
    gguf = Gguf(source)
    types = []
    for layer in range(64):
        for role in ("gate", "up"):
            name = f"blk.{layer}.ffn_{role}.weight"
            dims, kind, _ = gguf.tensors[name]
            if dims != [5120, 17408] or kind not in (8, 12, 13, 14):
                raise ValueError(f"Unsupported tensor: {name}: {dims}, {kind}")
            types.append({"name": name, "shape": dims, "type": kind})
    material = {"columns": 10496, "gguf_sha256": digest(source), "k": 5120,
                "kernel_version": "resident-full-k-i8-i32-bf16-column-scale-v1",
                "layers": 64,
                "layout_version": "full-k-colscale-n128-k128-nfrag-kfrag-k8-n8-v2",
                "quant_type_map": types,
                "recipe_version": "loom-f16-dequant-bf16-absmax-rne-i8-v1"}
    key = hashlib.sha256(json.dumps(material, separators=(",", ":")).encode()).hexdigest()
    replacements = {}
    for slot, filename in (("resident", "panels_gu.i8"), ("npu", "colscale_gu.f32")):
        item = params[slot]["files"][0]
        if item["transform"]["kind"] != "i8-panel":
            raise ValueError("This command only re-keys the original i8-panel recipe")
        old = item["path"]
        item["path"] = f'{item["transform"]["cache"]}/{key}/{filename}'
        replacements[old] = item["path"]
    atomic_json(path, card)
    lock_path = args.install / "model.json.lock"
    lock = json.loads(lock_path.read_text())
    for item in lock["files"]:
        if item["origin"] in replacements and item["origin"] != replacements[item["origin"]]:
            item["origin"] = replacements[item["origin"]]
            item.pop("size", None)
            item.pop("sha256", None)
    atomic_json(lock_path, lock)
    print(json.dumps({"content_key": key, "paths": replacements}, indent=2))


def command(args):
    return [str(args.binary), f"--devices={args.install}/devices.json",
            f"--model={args.install}/deployment.json",
            f'--listen={args.url.removeprefix("http://")}']


def status(args):
    with urllib.request.urlopen(args.url + "/v1/status", timeout=5) as response:
        return json.load(response)


def start(args):
    pid_path = args.install / "server.pid"
    if pid_path.exists():
        raise RuntimeError(f"Server pid file exists: {pid_path}; use stop first")
    try:
        status(args)
    except OSError:
        pass
    else:
        raise RuntimeError(f"An existing server owns {args.url}")
    log_path = args.install / "serve.log"
    with log_path.open("ab") as log:
        process = subprocess.Popen(command(args), cwd=args.install, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=log, start_new_session=True)
    pid_path.write_text(str(process.pid) + "\n")
    print(json.dumps({"pid": process.pid, "command": command(args), "log": str(log_path)}), flush=True)
    begin = time.monotonic()
    while time.monotonic() - begin < args.timeout:
        if process.poll() is not None:
            pid_path.unlink(missing_ok=True)
            raise RuntimeError(f"Server exited {process.returncode}; inspect {log_path}")
        try:
            snapshot = status(args)
            model = snapshot["data"][0]
            registration = model["loom"]["registration"]
            if registration == "ready":
                record = {"pid": process.pid, "ready_seconds": time.monotonic() - begin,
                          "command": command(args), "status": snapshot}
                atomic_json(args.install / "ready.json", record)
                print(json.dumps(record), flush=True)
                return
            if registration == "failed":
                raise RuntimeError(json.dumps(model))
        except (OSError, IndexError):
            pass
        time.sleep(2)
    raise TimeoutError(f"Server not ready after {args.timeout}s; inspect {log_path}")


def stop(args):
    path = args.install / "server.pid"
    if not path.exists():
        return
    pid = int(path.read_text())
    proc = Path(f"/proc/{pid}/cmdline")
    if proc.exists():
        actual = proc.read_bytes().split(b"\0")
        if f"--model={args.install}/deployment.json".encode() not in actual:
            raise RuntimeError(f"PID {pid} no longer identifies this installation")
        os.kill(pid, signal.SIGTERM)
        for _ in range(30):
            if not proc.exists() or not proc.read_bytes():
                break
            time.sleep(1)
        else:
            raise TimeoutError(f"Server {pid} did not exit after SIGTERM")
    path.unlink()
    print(f"stopped {pid}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--install", type=Path, default=BASE / ".local/install")
    p.add_argument("--binary", type=Path, default=BASE / ".local/bin/loom-serve")
    p.add_argument("--url", default="http://127.0.0.1:8082")
    p.add_argument("--timeout", type=float, default=900)
    sub = p.add_subparsers(dest="action", required=True)
    install_parser = sub.add_parser("install")
    install_parser.add_argument("--offline", action="store_true")
    install_parser.add_argument("--hf-cache")
    install_parser.add_argument("--abi", choices=("current", "original"), default="current")
    for name in ("checkpoint", "drafter", "vision", "tokenizer"):
        install_parser.add_argument("--" + name, type=Path)
    for name in ("rekey", "start", "stop", "serve", "derive", "status"):
        sub.add_parser(name)
    args = p.parse_args()
    args.install = args.install.absolute()
    args.binary = args.binary.absolute()
    temporary = BASE / ".local/tmp"
    temporary.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(temporary)
    if args.action == "status":
        print(json.dumps(status(args), indent=2))
    elif args.action == "serve":
        os.chdir(args.install)
        os.execv(args.binary, command(args))
    elif args.action == "derive":
        try:
            start(args)
        finally:
            stop(args)
    else:
        globals()[args.action](args)


if __name__ == "__main__":
    main()
