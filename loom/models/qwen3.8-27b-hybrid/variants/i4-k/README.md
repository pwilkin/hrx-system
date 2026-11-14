# Lossless K-panel experiment: consumer not qualified

The native `i4-k-panel` transform is implemented and its full output verified.
It is **not a working 4-bit resident FFN deployment**. The original programs
remain selected for serving; `llm.loom` and `resident_ffn.loom` are untouched.

## Storage and acquisition

The card contract is version 1, layout `n128-k256-v1`, kernel version
`resident-q4-k-affine-k32-v1`, with outputs `packed-tensors` and `tensor-map`.
It uses the same 128 gate/up tensors, K5120/N17408 source geometry and first
10496 resident rows as the i8 recipe. The content key includes the source SHA256,
ordered type/shape map, geometry, layout, numerical recipe, and kernel contract.
It does not collide with the original i8 key.

Each Q4_K N128/K256 tile has 2048 metadata bytes (the original 16 bytes per row,
including d/dmin and packed six-bit scales/minima) followed by 16384 code bytes.
The expanded code order is `[N/8, K/8, K%8, N%8]`, with consecutive lanes in the
low then high nibble. Each original super-block still uses 144 bytes for 256
weights: 4.5 bpw. There is no floating-point conversion or requantization.
Q5_K/Q6_K/Q8_0 tensors retain their original GGML bytes and need their own consumer
dispatch. This checkpoint's resident region has 110 Q4_K, 17 Q6_K and one Q8_0
tensor; it is not an all-Q4 checkpoint.

The packed file is `panels_gu.i4k`; it is indexed as
`blk.<layer>.ffn_<gate|up>.k_panel`. `tensor_map.u64` contains 128 records of four
little-endian uint64 values: GGML type, byte offset, byte length, value count.
The map is indexed as `tensor_map`. The shared native cache retains the existing
source identity checks, file locks, atomic staging, payload hashes, and receipt
validation. `LOOM_I4_VERIFY=1` additionally inverse-checks every Q4_K tile during
derivation. `LOOM_DERIVE_VERIFY=1` re-hashes cached source and payloads.

From the model directory, after `make build` and `make install`:

```sh
make stop
make derive-i4
make start
```

`derive-i4` creates a private study card, selects the new transforms in the
resident/npu scopes, and invokes the actual runtime loader. It expects the
existing consumer to refuse the new parameter names after successful derivation.
It records that failure and the complete cache receipt, then stops its process.
Any other registration failure is an error. It never calls a ready int8 endpoint
a 4-bit benchmark. The normal model card and its source programs are unchanged.

For an independent NumPy check of every code and metadata byte:

```sh
python tools/verify_i4.py \
  .local/install/parameter/Qwen3.8-27B-Q4_K_M.gguf \
  .local/install/parameter/derived-cache-i4k/<key>/panels_gu.i4k \
  --out .local/results/i4-verification.json
make probe-i4
```

The compiled probe uses the real `vldb.unpack.u4.to.u8x64` instruction followed
by `mma.s8s8.m8n8k8`. It is a compilation probe with private scratch storage,
not a runnable full FFN service or a hardware performance measurement.

## Why replacing the loads is insufficient

The original resident loop accumulates int32 through all K5120 before the GPU
applies one column scale. A Q4_K weight is `d * scale[g] * code - dmin * min[g]`,
with metadata changing every K32. Even ignoring FP16 boundary rounding, a correct
affine dot requires separate group dot products and activation sums before the
group results are scaled and combined. The current full-K int32 result has
discarded those group contributions.

The focused regression test uses two groups with identical code 1 and scales
1 and 2. Unit-basis activations give equal raw-code MMA results but true weights
1 and 2. No single output column scale can fix both. The raw unpack substitution
therefore fails before a speed screen or model accuracy comparison is meaningful.

The native registration failure is `no parameter found in index with key
'resident_half0'`. The existing binding is in `program/resident_ffn.loom:8060`,
where it requires `view<3439329280xi8>`. Its full-K accumulation loop begins at
line 1011; the GPU column-scale merge is in `program/llm.loom:78107` and the first
column-scale parameter binding is at line 81086. Merely renaming the new packed
buffers to those old keys would allow incorrect geometry and arithmetic.

A complete consumer still needs K32 affine reduction (including minima), mixed
Q6_K/Q8_0 handling, new DMA strides and resident storage descriptors, and a GPU
merge/output contract with the chosen FP16/BF16 boundary. This is outstanding
implementation work, not proof the hardware cannot support it. The missing
`gen_llm.py` prevents regeneration of the generated program; the durable master
source allows future reviewed edits, but no such numerical/interface rewrite
has been qualified here. Decode uses the existing GPU GGUF kernels, so changing
only this resident prefill path cannot establish the predicted decode speedup.

## Evidence from 2026-11-14

Native derivation produced 4,131,645,440 panel bytes (4.80517578125 bpw) plus a
4096-byte tensor map. It took 19.047341 seconds including the optional inverse
check; the cold loader pass including source hashing took 59.844343 seconds.
Independent verification checked all 23,091,200 Q4_K super-blocks, their
369,459,200 metadata bytes and 5,911,347,200 codes, plus 806,512,640 non-Q4 bytes.
All matched the source. Full evidence is under
`.synagent/artifacts/hybrid-durable/` at the repository root.

No 4-bit endpoint decode, prefill, TTFT, or evaluation score is available. No
claim about an end-to-end gain or where such a gain would be lost is supported.
