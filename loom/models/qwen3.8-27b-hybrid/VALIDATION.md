# Durable-base validation, 2026-11-14

The compilation base was imported at `a4de893c49` on `loom-working` and committed
as `25db83c1c7`. CMake Release with Clang 21.1.8 built the in-tree server/compiler
with the AMDGPU and XDNA drivers enabled. All ten original source hashes pass.
The generated model is served from this directory's `.local/install/`; its
three GGUF symlinks resolve into the default Hugging Face cache. No GGUF was
copied, and no installation link resolves into `.synagent/scratch`.

Two public publication wrappers required the leading control-state argument
accepted by the current host. The default current-ABI overlays change precisely
one signature line in each of `service.loom` and `control.loom`; all original
sources and model arithmetic are preserved. An actual chat request asking
`What is 2 + 2? Answer with one number.` returned:

```json
{"model":"qwen3.8-27b","choices":[{"message":{"role":"assistant","content":"4"},"finish_reason":"stop"}],"usage":{"prompt_tokens":25,"completion_tokens":2,"total_tokens":27,"prompt_tokens_details":{"cached_tokens":0}}}
```

This is an excerpt of the stored response, omitting only the response ID,
creation time, object name, choice index and null logprobs. Complete evidence
is in `.synagent/artifacts/hybrid-durable/smoke.json` at the repository root.

## Measurements actually performed

Both int8 runs used the durable sources, native JIT, draft depth 4, prefix cache
capacity 1, prefill capacity 1024, context capacity 262144, and two-bank mode.
The first used the newly rebuilt original runtime; the second used the runtime
with the new lossless transform added, while retaining the original int8
consumer. The saved older pre-restack binary was not used for these timings.

| Measurement | Int8 before transform changes | Int8 after transform changes | Lossless mixed K-panel |
|---|---:|---:|---:|
| Panel bytes | 6,878,658,560 | Same int8 panel, reused | 4,131,645,440 |
| Auxiliary bytes | 5,373,952 | Same column scales, reused | 4,096 |
| Cold native loader, including source hash | 172.063034 s | Cache reused | 59.844343 s |
| Packing, verification and publication only | Not separately instrumented | Not re-derived | 19.047341 s |
| Decode median, tok/s | 33.181152 | 32.859727 | Not served |
| Cold prefill, tok/s | 593.336201 | 554.380543 | Not served |
| Prefill median, tok/s | 701.451493 | 694.843076 | Not served |
| Decode-prompt TTFT median | 0.176048 s | 0.185765 s | Not served |
| Preserved battery | 15/24 | 15/24 | Not run |

These are measurements, not claims that small differences between the two int8
runs are caused by the loader changes. The decode medians differ by -0.969%;
cold prefill also varied across the two starts. No numerical compute path was
changed for the int8 consumer. All 24 recorded evaluation answers matched
between the two runs; a 4-bit accuracy comparison was not performed.

Each benchmark used three trials, `--decode-tokens 128 --prefill-tokens 16384`.
The server counted 12,972 prompt tokens. Full decode rates were
`[33.352934, 33.181152, 33.061638]` and
`[33.032349, 32.812922, 32.859727]` tok/s. Full prefill rates were
`[593.336201, 702.438480, 701.451493]` and
`[554.380543, 695.269976, 694.843076]` tok/s. Repeated prefill uses the configured
prefix cache. Prefill throughput includes the complete nonstreaming four-token
response; TTFT is measured separately on the short decode prompt.
TTFT trials were `[0.180256, 0.176048, 0.175108]` seconds before the runtime
change and `[3.236063, 0.185765, 0.184262]` afterward. The second run's first
request is a substantial latency outlier that the median does not capture.

## Format and compiler evidence

- CTest: all three selected executables passed: 25 card tests, four i4-K tests,
  and six existing i8 tests, including cache invalidation/full-hash checks.
- Python: 22 selected fetch/lock/manifest tests passed, including deferred
  acquisition of both i4-K outputs.
- The real native derivation inverse-verified every Q4_K tile before publishing
  the new content-keyed cache.
- Independent NumPy verification matched all 23,091,200 resident Q4_K blocks,
  including 369,459,200 metadata bytes and 5,911,347,200 codes. It separately
  compared all 806,512,640 Q6_K/Q8_0 bytes against the checkpoint.
- A later `LOOM_DERIVE_VERIFY=1` pass reused the panel after re-hashing the source
  and both payloads: `source_hashes=1 payload_hashes=2 verify=1`, 50.922004 s.
- `make probe-i4` emitted a 1,088-byte XDNA artifact using unsigned nibble unpack
  followed by the existing signed int8 MMA. This is compile evidence only.

The full K-panel is 4.80517578125 bpw, 39.9353% smaller than the original int8
panel. It retains the original higher-bit tensors. Native registration refuses
the unchanged consumer with `no parameter found in index with key
'resident_half0'`. The focused arithmetic counterexample also proves that raw
nibbles cannot share the old full-K column-scale contract. A complete affine
K32 reduction and mixed-type resident consumer remain unimplemented. There is
no served 4-bit speedup, no 4-bit score, and no measured attribution of the
synthetic format prediction to end-to-end stages.

Reproduce with `make build`, `make install ARGS=--offline`, `make start`,
`make bench`, and `make eval` from this model directory. The original int8
variant is the supported serving configuration. `make derive-i4` is explicitly
a derivation/consumer-boundary experiment; see its README before invoking it.
