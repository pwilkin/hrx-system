#!/usr/bin/env python3
"""Independently verify every packed metadata byte/code against the source GGUF."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from quantstudy import BLOCK_BYTES, BLOCK_ELEMS, Gguf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    gguf = Gguf(args.source)
    descriptors = np.fromfile(
        args.panel.with_name("tensor_map.u64"), dtype="<u8"
    ).reshape(128, 4)
    q4_blocks = other_bytes = cursor = 0
    with args.source.open("rb") as source, args.panel.open("rb") as panel:
        for t in range(128):
            name = f"blk.{t // 2}.ffn_{'up' if t % 2 else 'gate'}.weight"
            dims, kind, offset = gguf.tensors[name]
            assert dims == [5120, 17408]
            row_bytes = 5120 // BLOCK_ELEMS[kind] * BLOCK_BYTES[kind]
            assert descriptors[t].tolist() == [
                kind,
                cursor,
                10496 * row_bytes,
                10496 * 5120,
            ]
            source.seek(gguf.data_start + offset)
            for _ in range(10496 // 128):
                raw_bytes = source.read(128 * row_bytes)
                packed_bytes = panel.read(128 * row_bytes)
                assert len(raw_bytes) == len(packed_bytes) == 128 * row_bytes
                if kind != 12:
                    assert raw_bytes == packed_bytes, name
                    other_bytes += len(raw_bytes)
                    continue
                raw = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(128, 20, 144)
                packed = np.frombuffer(packed_bytes, dtype=np.uint8).reshape(20, 18432)
                metadata = packed[:, :2048].reshape(20, 128, 16).transpose(1, 0, 2)
                assert np.array_equal(metadata, raw[:, :, :16]), name
                expanded = np.stack(
                    (packed[:, 2048:] & 15, packed[:, 2048:] >> 4), axis=-1
                )
                codes = (
                    expanded.reshape(20, 16, 32, 8, 8)
                    .transpose(1, 4, 0, 2, 3)
                    .reshape(128, 20, 256)
                )
                original = raw[:, :, 16:].reshape(128, 20, 4, 32)
                original = np.stack((original & 15, original >> 4), axis=3).reshape(
                    128, 20, 256
                )
                assert np.array_equal(codes, original), name
                q4_blocks += 128 * 20
            cursor += 10496 * row_bytes
        assert panel.read(1) == b""
    result = {
        "verified": True,
        "q4_superblocks": q4_blocks,
        "q4_metadata_bytes": q4_blocks * 16,
        "q4_codes": q4_blocks * 256,
        "non_q4_bytes_verified": other_bytes,
        "panel_bytes": cursor,
        "seconds": time.perf_counter() - start,
        "contract": "all original Q4_K metadata bits and integer codes; non-Q4 bytes unchanged",
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
