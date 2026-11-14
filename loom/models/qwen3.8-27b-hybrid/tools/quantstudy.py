#!/usr/bin/env python3
"""How much does the existing 4-bit quant cost, and can it be repacked?

Answers three questions on the real Qwen3.8-27B Q4_K_M file:

1. What block structure does each tensor actually carry (Q4_K / Q6_K / Q8_0)?
2. Is a layout-only repack lossless?  Decode every block to floats, then
   re-encode with the *same* block parameters, and compare bytes.  A repack that
   keeps the block metadata (d, dmin, sub-block scales) must reproduce the file
   exactly; anything that changes the block structure must not.
3. What would requantizing to a symmetric int4 panel cost?  For representative
   tensors, quantize the decoded weights to symmetric int4 with one scale per
   32 / 128 / 256 values and report RMSE against the values the model actually
   uses at load time.
"""

from __future__ import annotations

import json
import struct
import sys

import numpy as np

GGML_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
              8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 30: "BF16"}

BLOCK_BYTES = {0: 4, 1: 2, 2: 18, 3: 20, 6: 22, 7: 24, 8: 34, 12: 144, 13: 176,
               14: 210, 30: 2}
BLOCK_ELEMS = {0: 1, 1: 1, 2: 32, 3: 32, 6: 32, 7: 32, 8: 32, 12: 256, 13: 256,
               14: 256, 30: 1}


class Gguf:
    def __init__(self, path: str):
        self.path = path
        with open(path, "rb") as handle:
            assert handle.read(4) == b"GGUF"
            self.version = struct.unpack("<I", handle.read(4))[0]
            tensor_count = struct.unpack("<Q", handle.read(8))[0]
            kv_count = struct.unpack("<Q", handle.read(8))[0]
            self.metadata = {}
            for _ in range(kv_count):
                key = self._string(handle)
                self.metadata[key] = self._value(handle)
            self.tensors = {}
            for _ in range(tensor_count):
                name = self._string(handle)
                n_dims = struct.unpack("<I", handle.read(4))[0]
                dims = [struct.unpack("<Q", handle.read(8))[0] for _ in range(n_dims)]
                qtype = struct.unpack("<I", handle.read(4))[0]
                offset = struct.unpack("<Q", handle.read(8))[0]
                self.tensors[name] = (dims, qtype, offset)
            position = handle.tell()
            self.data_start = (position + 31) // 32 * 32

    @staticmethod
    def _string(handle) -> str:
        length = struct.unpack("<Q", handle.read(8))[0]
        return handle.read(length).decode("utf-8", "replace")

    def _value(self, handle):
        kind = struct.unpack("<I", handle.read(4))[0]
        simple = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
                  7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
        if kind in simple:
            return struct.unpack(simple[kind], handle.read(struct.calcsize(simple[kind])))[0]
        if kind == 8:
            return self._string(handle)
        if kind == 9:
            element = struct.unpack("<I", handle.read(4))[0]
            count = struct.unpack("<Q", handle.read(8))[0]
            if count > 32:
                for _ in range(count):
                    self._skip_element(element, handle)
                return f"<array {count} of {element}>"
            # GGUF arrays declare the element type once in the header; the
            # elements themselves carry no type tag.
            return [self._element(element, handle) for _ in range(count)]
        raise ValueError(kind)

    ELEMENT_FORMAT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
                      6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

    def _element(self, element: int, handle):
        if element in self.ELEMENT_FORMAT:
            fmt = self.ELEMENT_FORMAT[element]
            return struct.unpack(fmt, handle.read(struct.calcsize(fmt)))[0]
        if element == 8:
            return self._string(handle)
        raise ValueError(element)

    def _skip_element(self, element: int, handle) -> None:
        if element == 8:
            handle.seek(struct.unpack("<Q", handle.read(8))[0], 1)
            return
        size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
                10: 8, 11: 8, 12: 8}.get(element, 8)
        handle.seek(size, 1)

    def raw(self, name: str) -> bytes:
        dims, qtype, offset = self.tensors[name]
        count = 1
        for dim in dims:
            count *= dim
        nbytes = count // BLOCK_ELEMS[qtype] * BLOCK_BYTES[qtype]
        with open(self.path, "rb") as handle:
            handle.seek(self.data_start + offset)
            return handle.read(nbytes)


def fp16(data: bytes) -> float:
    return float(np.frombuffer(data, dtype=np.float16)[0])


def get_scale_min_k4(index: int, scales: bytes):
    """ggml's 6-bit scale/min unpacking for one Q4_K super-block."""
    if index < 4:
        return scales[index] & 63, scales[index + 4] & 63
    return ((scales[index + 4] & 0xF) | ((scales[index - 4] >> 6) << 4),
            ((scales[index + 4] >> 4) | ((scales[index] >> 6) << 4)))


def decode_q4_k(block: bytes) -> np.ndarray:
    d = fp16(block[0:2])
    dmin = fp16(block[2:4])
    scales = block[4:16]
    qs = block[16:144]
    out = np.empty(256, dtype=np.float32)
    sub = 0
    for j in range(0, 256, 64):
        sc0, mn0 = get_scale_min_k4(sub + 0, scales)
        sc1, mn1 = get_scale_min_k4(sub + 1, scales)
        d1, m1 = d * sc0, dmin * mn0
        d2, m2 = d * sc1, dmin * mn1
        base = (sub // 2) * 32
        chunk = np.frombuffer(qs[base:base + 32], dtype=np.uint8)
        out[j:j + 32] = d1 * (chunk & 0xF) - m1
        out[j + 32:j + 64] = d2 * (chunk >> 4) - m2
        sub += 2
    return out


def repack_q4_k(block: bytes) -> bytes:
    """Rebuild a Q4_K block from its own parameters and codes.

    This is what a layout-only repack does: keep d, dmin and the six-bit
    scales/mins, extract the four-bit codes, and write them back in the order
    the consumer wants. If the rebuilt bytes equal the original, the block
    carries no information beyond those parameters and codes, so reordering it
    cannot lose precision.
    """
    d = fp16(block[0:2])
    dmin = fp16(block[2:4])
    scales = block[4:16]
    values = decode_q4_k(block)
    codes = np.zeros(128, dtype=np.uint8)
    sub = 0
    for j in range(0, 256, 64):
        sc0, mn0 = get_scale_min_k4(sub + 0, scales)
        sc1, mn1 = get_scale_min_k4(sub + 1, scales)
        d1, m1 = d * sc0, dmin * mn0
        d2, m2 = d * sc1, dmin * mn1
        low = (np.clip(np.round((values[j:j + 32] + m1) / d1), 0, 15).astype(np.uint8)
               if d1 else np.zeros(32, dtype=np.uint8))
        high = (np.clip(np.round((values[j + 32:j + 64] + m2) / d2), 0, 15).astype(np.uint8)
                if d2 else np.zeros(32, dtype=np.uint8))
        base = (sub // 2) * 32
        codes[base:base + 32] = low | (high << 4)
        sub += 2
    return block[0:16] + codes.tobytes()


def decode_q6_k(block: bytes) -> np.ndarray:
    ql = np.frombuffer(block[0:128], dtype=np.uint8)
    qh = np.frombuffer(block[128:192], dtype=np.uint8)
    scales = np.frombuffer(block[192:208], dtype=np.int8).astype(np.float32)
    d = fp16(block[208:210])
    out = np.empty(256, dtype=np.float32)
    for half in range(2):
        ql_part = ql[half * 64:(half + 1) * 64]
        qh_part = qh[half * 32:(half + 1) * 32]
        q1 = (((ql_part[0:32] & 0xF) | ((qh_part[0:32] >> 0) & 3) << 4).astype(np.int16) - 32)
        q2 = (((ql_part[32:64] & 0xF) | ((qh_part[0:32] >> 2) & 3) << 4).astype(np.int16) - 32)
        q3 = (((ql_part[0:32] >> 4) | ((qh_part[0:32] >> 4) & 3) << 4).astype(np.int16) - 32)
        q4 = (((ql_part[32:64] >> 4) | ((qh_part[0:32] >> 6) & 3) << 4).astype(np.int16) - 32)
        # ggml: is = l//16, so the eight sub-block scales interleave across each 32-value strip.
        pick = (np.arange(32) // 16) + half * 8
        base = half * 128
        out[base:base + 32] = d * scales[pick + 0] * q1
        out[base + 32:base + 64] = d * scales[pick + 2] * q2
        out[base + 64:base + 96] = d * scales[pick + 4] * q3
        out[base + 96:base + 128] = d * scales[pick + 6] * q4
    return out


def symmetric_int4(values: np.ndarray, group: int) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric int4, one scale per `group` values, values in [-8, 7]."""
    length = values.shape[0]
    quantized = np.empty(length, dtype=np.float32)
    for start in range(0, length, group):
        chunk = values[start:start + group]
        scale = float(np.abs(chunk).max()) / 7.0 if chunk.size else 0.0
        if scale == 0.0:
            quantized[start:start + group] = chunk
            continue
        levels = np.clip(np.round(chunk / scale), -8, 7)
        quantized[start:start + group] = levels * scale
    return quantized


def main() -> None:
    path = sys.argv[1]
    gguf = Gguf(path)
    print("file", path)
    print("tensors", len(gguf.tensors), "version", gguf.version)
    print("file_type", gguf.metadata.get("general.file_type"))

    cases = ["blk.16.ffn_down.weight", "blk.16.ffn_gate.weight",
             "blk.16.ffn_up.weight", "blk.16.attn_qkv.weight",
             "blk.16.attn_output.weight", "output.weight",
             "token_embd.weight", "blk.16.ssm_out.weight"]

    print("\n== round-trip and requantization error per tensor ==")
    print("%-26s %-6s %9s %9s %9s %9s %9s" %
          ("tensor", "type", "rms", "rt_exact", "q4_g32", "q4_g128", "q4_g256"))
    for name in cases:
        if name not in gguf.tensors:
            print(f"{name}: absent")
            continue
        dims, qtype, offset = gguf.tensors[name]
        kind = GGML_TYPES[qtype]
        raw = gguf.raw(name)
        if kind == "Q4_K":
            blocks = [raw[i:i + 144] for i in range(0, 144 * 8, 144)]
            values = np.concatenate([decode_q4_k(b) for b in blocks])
            # Layout-only check: the same block parameters must reproduce bytes.
            rebuilt = [repack_q4_k(b) for b in blocks]
            exact = sum(1 for a, b in zip(rebuilt, blocks) if a == b)
            rt = f"{exact}/{len(blocks)}"
        elif kind == "Q6_K":
            blocks = [raw[i:i + 210] for i in range(0, 210 * 8, 210)]
            values = np.concatenate([decode_q6_k(b) for b in blocks])
            rt = "n/a"
        else:
            print(f"{name}: {kind} (not measured)")
            continue
        rms = float(np.sqrt(np.mean(values.astype(np.float64) ** 2)))
        errors = []
        for group in (32, 128, 256):
            quant = symmetric_int4(values, group)
            error = float(np.sqrt(np.mean((values - quant).astype(np.float64) ** 2)))
            errors.append(error)
        print("%-26s %-6s %9.5f %9s %9.5f %9.5f %9.5f" %
              (name, kind, rms, rt, errors[0], errors[1], errors[2]))
        print("     relative rmse  g32 %.2f%%  g128 %.2f%%  g256 %.2f%%" %
              (100 * errors[0] / rms, 100 * errors[1] / rms, 100 * errors[2] / rms))


if __name__ == "__main__":
    main()
