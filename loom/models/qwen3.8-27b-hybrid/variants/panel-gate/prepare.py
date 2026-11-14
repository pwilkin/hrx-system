#!/usr/bin/env python3
"""Prepare isolated panel-traffic diagnostics without changing the masters."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import struct
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    args = parser.parse_args()
    base = Path(__file__).resolve().parents[2]
    root = base.parents[2]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    source = (base / "program/resident_ffn.loom").read_text()
    asm = source.split("aie2p.target<array>")[0]
    variants = {"full": source}
    pattern = re.compile(r"(%r0_[34]_acopyh = kernel.async.copy [^\n]+\n)(%r0_[34]_bcopyh = kernel.async.copy [^\n]+\n)(%r0_[34]_grouph = kernel.async.group [^\n]+\nkernel.async.wait [^\n]+\n)")
    assert len(pattern.findall(source)) == 4

    def repeats(match):
        activation, line, group = match.groups()
        line = line.rstrip()
        prefix = line.split("_bcopyh")[0]
        extra = []
        for i in range(3):
            extra.append(line.replace(prefix + "_bcopyh", prefix + f"_extra{i}"))
            extra.append(f"{prefix}_extra_group{i} = kernel.async.group {prefix}_extra{i} : kernel.async.token -> kernel.async.group")
            extra.append(f"kernel.async.wait {prefix}_extra_group{i} {{newer_groups = 0}} : kernel.async.group")
        return "\n".join(extra) + "\n" + activation + line + "\n" + group

    variants["weight4"] = pattern.sub(repeats, source)
    def once(match):
        activation, line, group = match.groups()
        line = line.rstrip()
        prefix = line.split("_bcopyh")[0]
        return (f"{prefix}_first_k = index.cmp eq, {prefix}_kp, %zero : index\n"
                f"scf.if {prefix}_first_k {{\n" + line + "\n"
                f"{prefix}_first_group = kernel.async.group {prefix}_bcopyh : kernel.async.token -> kernel.async.group\n"
                f"kernel.async.wait {prefix}_first_group {{newer_groups = 0}} : kernel.async.group\n}}\n" + activation + group)

    no_weight = pattern.sub(once, source)
    no_weight, count = re.subn(r"(%r0_[34]_grouph = kernel.async.group %r0_[34]_acopyh), %r0_[34]_bcopyh : kernel.async.token, kernel.async.token", r"\1 : kernel.async.token", no_weight)
    assert count == 4
    variants["no_weight"] = no_weight
    for name, value in (("no_mma", source), ("no_weight_no_mma", no_weight)):
        value, count = re.subn(r"^low.invoke @mkc\([^\n]+\n", "", value, flags=re.M)
        assert count == 32
        variants[name] = value
    def inputs_once(match):
        prefix = match.group(1).split("_acopyh")[0]
        return (f"{prefix}_first_inputs = index.cmp eq, {prefix}_kp, %zero : index\n"
                f"scf.if {prefix}_first_inputs {{\n{match.group(0)}}}\n")
    no_input = pattern.sub(inputs_once, source)
    relay_copy = re.compile(r"(%r[1-7]_[34]_acopyr = kernel.async.copy [^\n]+\n%r[1-7]_[34]_agroupr = kernel.async.group [^\n]+\nkernel.async.wait [^\n]+\n)")
    def relay_once(match):
        prefix = match.group(1).split("_acopyr")[0]
        return (f"{prefix}_first_inputs = index.cmp eq, {prefix}_kp, %zero : index\n"
                f"scf.if {prefix}_first_inputs {{\n{match.group(0)}}}\n")
    no_input, count = relay_copy.subn(relay_once, no_input)
    assert count == 14
    variants["input_once"] = no_input
    variants["input_once_no_mma"] = re.sub(r"^low.invoke @mkc\([^\n]+\n", "", no_input, flags=re.M)
    relay_loop = re.compile(r"(scf.for %r[1-7]_[34]_ci[ml] = [^\n]+\n[^\n]+\n[^\n]+\n[^\n]+\n}\n)")
    def relay_copy_once(match):
        prefix = re.search(r"%r[1-7]_[34]", match.group(0)).group(0)
        return (f"{prefix}_first_relay = index.cmp eq, {prefix}_kp, %zero : index\n"
                f"scf.if {prefix}_first_relay {{\n{match.group(0)}}}\n")
    variants["relay_once"], count = relay_loop.subn(relay_copy_once, source)
    assert count == 14
    manifest = {"source_sha256": hashlib.sha256(source.encode()).hexdigest(), "variants": {}}
    for name, value in variants.items():
        assert value.split("aie2p.target<array>")[0] == asm
        (out / f"{name}.loom").write_text(value)
        standalone = value.split("command.def public @resident_lifetime")[0]
        standalone = standalone.replace('aie2p.target<array> @npu', 'aie2p.target<array> @npu {device_profile = "amd.xdna.strix_halo.17f0_11"}')
        (out / f"{name}-standalone.loom").write_text(standalone)
        manifest["variants"][name] = hashlib.sha256(value.encode()).hexdigest()
    for columns in (8192, 9216):
        request = [0] * 48
        request[0] = request[16] = 256
        request[32], request[33] = 1, columns
        (out / f"request-{columns}.bin").write_bytes(struct.pack("<48i", *request))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    original = root / "loom/src/loom/tools/loom-run/main.c"
    runner = original.read_text().split("int loom_run_main(")[0]
    runner += (Path(__file__).parent / "runner_body.c").read_text()
    (out / "runner-main.c").write_text(runner)
    commands = subprocess.check_output(["ninja", "-C", str(args.build), "-t", "commands", "loom-run"], text=True).splitlines()
    compile_line = next(line for line in commands if " -c " in line and line.endswith(str(original)))
    compile_args = shlex.split(compile_line)
    compile_args[compile_args.index("-o") + 1] = str(out / "runner-main.o")
    compile_args[compile_args.index("-c") + 1] = str(out / "runner-main.c")
    if "-MF" in compile_args:
        compile_args[compile_args.index("-MF") + 1] = str(out / "runner-main.d")
    subprocess.run(compile_args, cwd=args.build, check=True)
    link_line = commands[-1].removeprefix(": && ").removesuffix(" && :")
    link_args = shlex.split(link_line)
    for i, arg in enumerate(link_args):
        if arg.startswith("-Wl,@"):
            response = (args.build / arg[5:]).read_text()
            assert response.count("loom/src/loom/tools/loom-run/libloom_tools_loom-run_main.a") == 1
            response = response.replace("loom/src/loom/tools/loom-run/libloom_tools_loom-run_main.a", str(out / "runner-main.o"))
            (out / "runner-link.rsp").write_text(response)
            link_args[i] = "-Wl,@" + str(out / "runner-link.rsp")
    link_args[link_args.index("-o") + 1] = str(out / "resident-run")
    for i, arg in enumerate(link_args):
        if arg.endswith("/libloom_tools_loom-run_main.a"):
            link_args[i] = str(out / "runner-main.o")
        if arg.startswith("--dependency-file="):
            link_args[i] = "--dependency-file=" + str(out / "runner-link.d")
    subprocess.run(link_args, cwd=args.build, check=True)
    (out / "build-commands.json").write_text(json.dumps([compile_args, link_args], indent=2) + "\n")
    manifest["native"] = {}
    for name in variants:
        command = [str(base / ".local/bin/loom-compile"), str(out / f"{name}-standalone.loom"),
                   "--format=xdna", f"--output={out}/{name}.xdna", "--compile-report=summary",
                   f"--compile-report-output={out}/{name}-compile.json"]
        with (out / f"{name}-compile.log").open("w") as log:
            subprocess.run(command, stdout=log, stderr=log, check=True)
        manifest["native"][name] = {"command": command,
                                   "sha256": hashlib.sha256((out / f"{name}.xdna").read_bytes()).hexdigest()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
