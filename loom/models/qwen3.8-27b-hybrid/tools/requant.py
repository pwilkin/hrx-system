#!/usr/bin/env python3
"""Stream a GGUF and requantize its Q4_K tensors to symmetric int4.

Every Q4_K super-block is 144 bytes for 256 values whatever its scale/min
choice, so this rewrites in place: same tensor, same byte offset, same file
length. Two choices are made per 32-value group:

  * the intensity stays ``d * scale``, so the code range is unchanged
  * the offset is carried by the min term (``min_g = scale_g``,
    ``dmin = 8 * d``), so each group decodes to ``step * (code - 8)``: symmetric
    int4 (two's-complement codes) written as offset binary, which is what
    ``V_DOT8_I32_IU4`` can consume directly. Setting ``dmin = 0`` instead would
    leave every value non-negative, since the Q4_K codes are unsigned.

Q6_K, Q8_0, Q4_0 and F32 tensors are copied through untouched, which is the
"keep the sensitive tensors" half of the policy.
"""

from __future__ import annotations

import struct
import sys

import numpy as np

TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
         8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 30: "BF16"}
BLOCK_BYTES = {0: 4, 1: 2, 2: 18, 3: 20, 6: 22, 7: 24, 8: 34, 12: 144, 13: 176,
               14: 210, 30: 2}
BLOCK_ELEMS = {0: 1, 1: 1, 2: 32, 3: 32, 6: 32, 7: 32, 8: 32, 12: 256, 13: 256,
               14: 256, 30: 2}


def parse_header(path: str):
    with open(path, "rb") as handle:
        assert handle.read(4) == b"GGUF"
        version = struct.unpack("<I", handle.read(4))[0]
        tensor_count = struct.unpack("<Q", handle.read(8))[0]
        kv_count = struct.unpack("<Q", handle.read(8))[0]

        def string():
            length = struct.unpack("<Q", handle.read(8))[0]
            return handle.read(length)

        def skip_value():
            kind = struct.unpack("<I", handle.read(4))[0]
            simple = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8,
                      11: 8, 12: 8}
            if kind in simple:
                handle.seek(simple[kind], 1)
            elif kind == 8:
                string()
            elif kind == 9:
                element = struct.unpack("<I", handle.read(4))[0]
                count = struct.unpack("<Q", handle.read(8))[0]
                if element == 8:
                    for _ in range(count):
                        string()
                else:
                    handle.seek(simple[element] * count, 1)
            else:
                raise ValueError(kind)

        for _ in range(kv_count):
            string()
            skip_value()
        tensors = []
        for _ in range(tensor_count):
            name = string().decode()
            n_dims = struct.unpack("<I", handle.read(4))[0]
            dims = [struct.unpack("<Q", handle.read(8))[0] for _ in range(n_dims)]
            qtype = struct.unpack("<I", handle.read(4))[0]
            offset = struct.unpack("<Q", handle.read(8))[0]
            tensors.append((name, dims, qtype, offset))
        data_start = (handle.tell() + 31) // 32 * 32
    return version, tensors, data_start


def get_scale_min_k4(index, scales):
    """Vectorized ggml 6-bit scale/min unpacking: scales is (n, 12) uint8."""
    if index < 4:
        return scales[:, index] & 63, scales[:, index + 4] & 63
    return (((scales[:, index + 4] & 0xF) | ((scales[:, index - 4] >> 6) << 4)),
            ((scales[:, index + 4] >> 4) | ((scales[:, index] >> 6) << 4)))


def decode_q4_k(raw: np.ndarray) -> np.ndarray:
    """raw is (n, 144) uint8 -> (n, 256) float32."""
    n = raw.shape[0]
    d = raw[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(n)
    dmin = raw[:, 2:4].copy().view(np.float16).astype(np.float32).reshape(n)
    scales = raw[:, 4:16]
    qs = raw[:, 16:144]
    out = np.empty((n, 256), dtype=np.float32)
    for group in range(4):
        sc0, mn0 = get_scale_min_k4(2 * group, scales)
        sc1, mn1 = get_scale_min_k4(2 * group + 1, scales)
        chunk = qs[:, group * 32:(group + 1) * 32]
        out[:, group * 64:group * 64 + 32] = (
            d[:, None] * sc0[:, None] * (chunk & 0xF) - dmin[:, None] * mn0[:, None])
        out[:, group * 64 + 32:group * 64 + 64] = (
            d[:, None] * sc1[:, None] * (chunk >> 4) - dmin[:, None] * mn1[:, None])
    return out


def encode_symmetric_q4_k(values: np.ndarray) -> np.ndarray:
    """(n, 256) float32 -> (n, 144) uint8, symmetric int4 in Q4_K parameters.

    Q4_K decodes ``d * scale * code - dmin * min`` with unsigned codes, so a
    symmetric quantizer has to put the offset in the min term: with
    ``min_g = scale_g`` and ``dmin = 8 * d`` every group decodes to
    ``step * (code - 8)``, i.e. exactly two's-complement int4 written as offset
    binary. Without that, ``dmin = 0`` would make every value non-negative.
    """
    n = values.shape[0]
    grouped = values.reshape(n, 8, 32)
    magnitude = np.abs(grouped).max(axis=2)              # (n, 8)
    peak = magnitude.max(axis=1).astype(np.float32)      # (n,)
    peak[peak == 0] = 1.0
    scale6 = np.round(magnitude / peak[:, None] * 63.0).astype(np.uint8)
    scale6[scale6 == 0] = 1
    step = magnitude / 7.0                               # per-group step
    step[step == 0] = peak[:, None].repeat(8, axis=1)[step == 0] / 7.0
    codes = np.clip(np.round(grouped / step[:, :, None]) + 8.0, 0, 15).astype(np.uint8)
    codes = codes.reshape(n, 256)                        # group-major, as Q4_K packs it
    d = (peak / 7.0 / 63.0).astype(np.float16)           # intensity = d * scale6
    packed = np.zeros((n, 12), dtype=np.uint8)
    for index in range(8):
        sc = scale6[:, index]
        if index < 4:
            packed[:, index] |= sc & 63
            packed[:, index + 4] |= sc & 63              # min identical to scale
        else:
            packed[:, index - 4] |= ((sc >> 4) & 3) << 6
            packed[:, index] |= ((sc >> 4) & 3) << 6
            packed[:, index + 4] |= sc & 0xF
            packed[:, index + 4] |= (sc & 0xF) << 4
    qs = np.zeros((n, 128), dtype=np.uint8)
    for group in range(4):
        qs[:, group * 32:(group + 1) * 32] = (
            codes[:, group * 64:group * 64 + 32] |
            (codes[:, group * 64 + 32:group * 64 + 64] << 4))
    out = np.empty((n, 144), dtype=np.uint8)
    out[:, 0:2] = d.view(np.uint8).reshape(n, 2)
    out[:, 2:4] = (d * 8.0).astype(np.float16).view(np.uint8).reshape(n, 2)
    out[:, 4:16] = packed
    out[:, 16:144] = qs
    return out


SKIP_TENSORS = ('token_embd',)


def main() -> None:
    source, destination = sys.argv[1], sys.argv[2]
    version, tensors, data_start = parse_header(source)
    total_blocks = 0
    rewritten = 0
    with open(source, "rb") as reader, open(destination, "wb") as writer:
        header = reader.read(data_start)
        writer.write(header)
        for name, dims, qtype, offset in tensors:
            count = 1
            for dim in dims:
                count *= dim
            nbytes = count // BLOCK_ELEMS[qtype] * BLOCK_BYTES[qtype]
            reader.seek(data_start + offset)
            writer.seek(data_start + offset)
            remaining = nbytes
            while remaining:
                take = min(remaining, 64 * 1024 * 1024)
                take -= take % BLOCK_BYTES[qtype]
                if take == 0:
                    take = BLOCK_BYTES[qtype]
                block = reader.read(take)
                if TYPES[qtype] == "Q4_K" and not any(skip in name for skip in SKIP_TENSORS):
                    blocks = np.frombuffer(block, dtype=np.uint8).reshape(-1, 144)
                    values = decode_q4_k(blocks)
                    writer.write(encode_symmetric_q4_k(values).tobytes())
                    rewritten += blocks.shape[0]
                else:
                    writer.write(block)
                remaining -= take
                total_blocks += take // BLOCK_BYTES[qtype]
            writer.flush()
    print(f"rewrote {rewritten} Q4_K super-blocks of {total_blocks} blocks total")


if __name__ == "__main__":
    main()
