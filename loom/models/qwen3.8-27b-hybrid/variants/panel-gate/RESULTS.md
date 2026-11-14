# Resident int8 panel DMA gate — 2026-11-14

**Decision: no-go for a 4-bit consumer motivated by external panel-DMA
savings.** Removing 97.5% of the weight-panel transfers saves **2.790%** of
resident service time at N9216 and **2.617%** at N8192. No 4-bit consumer,
requantization, or new AIE assembly was implemented. The original int8
deployment is restored and serving at `127.0.0.1:8082`, PID **130746**.

These are new measurements on the gfx1151 / XDNA2 machine, against
`loom-working` base `987752aa000c20d7ff2fa66d5af3afef8a85fcbe`.
All performance numbers below come from this campaign. The initial runs
overlapped an unrelated CPU audit and were excluded; the complete native
and served campaign was repeated after that audit exited.

**What the timing establishes.** This is a marginal intervention measurement,
not an exclusive DMA-versus-MMA counter breakdown. In the original schedule,
almost all external weight-panel transfer work can disappear with only a
2.6–2.8% reduction in elapsed resident time. Removing the `@mkc` core call,
which includes MMA instructions and its local operand/accumulator operations,
saves 19.0%. Removing most external inputs and all core calls still leaves
57.8% of the original time. The evidence rejects external panel bytes as the
dominant bottleneck; it does not establish pure MMA issue as the remaining
bottleneck. Activation traffic, local movement, channel protocol, output,
and their scheduling remain material.

| N9216 intervention | Median seconds | Five-trial range, seconds | Time saved vs pooled original |
| --- | ---: | ---: | ---: |
| Original, before | 2.124236 | 2.123021–2.124899 | 0.063% |
| Weight transfers only on K-panel zero | 2.066269 | 2.065582–2.067379 | **2.790%** |
| Omit `@mkc` core calls | 1.721730 | 1.721075–1.724824 | **18.999%** |
| Weight reduction + omit core calls | 1.310204 | 1.310003–1.310776 | 38.360% |
| Weight and activation transfers only on K-panel zero | 1.741309 | 1.737224–1.742298 | 18.078% |
| All input reduction + omit core calls | 1.228170 | 1.226900–1.231853 | 42.219% |
| Local weight relay copies only on K-panel zero | 2.606669 | 2.602496–2.607514 | **−22.634%** |
| Four copies of every weight tile | 3.917737 | 3.908974–4.096942 | −84.314% |
| Original, after | 2.128654 | 2.126245–2.129915 | −0.145% |

The pooled original median is **2.125572264 s**, using all ten measured
original trials. Suppressing weight transfers saves **0.059303313 s**.
The same suppression with core calls omitted saves **0.411525419 s** relative
to the core-omitted arm. These effects interact: they cannot be added into
exclusive percentages. The relay suppression became slower, so the remaining
1.228 s cannot be labeled removable relay-copy overhead.

| N8192 intervention | Median seconds | Five-trial range, seconds |
| --- | ---: | ---: |
| Original, before | 1.891377 | 1.889500–1.947522 |
| Weight transfers only on K-panel zero | 1.840032 | 1.838925–1.841897 |
| Original, after | 1.888725 | 1.887902–1.889458 |

The N8192 pooled original median is **1.889479197 s**; the marginal saving
is **0.049446698 s**, or **2.617%**. The 1.947522 s original trial is retained
in the reported range and median calculation.

Each native invocation runs the original 32-worker resident dataflow through
256 generations (64 layers, gate/up, two activation banks), K5120, with real
cached int8 weights and fixed activations of one. All requests are posted
before execution, removing inter-generation GPU request gaps. Allocation,
panel upload, compilation, and output readback are outside the
`CLOCK_MONOTONIC_RAW` submission-to-completion timer. Each arm has one warmup
and five measured invocations. The 12 arm executions completed all **72**
invocations, including warmups, and all 16 terminal response slots reached
generation 256. This is resident service time, not an inferred fraction of
the complete served request.

The suppression arms retain one transfer per 40 K128 panels. They retain
the original assembly and MMA call count unless explicitly omitting core
calls. They reuse stale weights and are timing diagnostics, not numerically
valid models. The `weight4` arm instead reads the correct tile four times
and preserves arithmetic; the three extra copies each have their own wait.
It therefore changes both bytes and submission/wait overhead. Its positive
traffic slope must not be called a pure bandwidth measurement or extrapolated
backwards to predict the benefit of halving bytes. The first 256 printed
output elements agree between both original arms and `weight4`; this is a
sampled output check, not a complete tensor oracle or a quality evaluation.

Calculated from the executed source loop geometry, one N9216 invocation
requests 12,079,595,520 external weight bytes and 48,318,382,080 activation
bytes. Weights are only 20% of these external input bytes. The local relay
payload is 84,557,168,640 bytes, each read and written, and output traffic is
9,663,676,416 bytes. These are source-derived byte counts, not hardware DMA
counters or measured bandwidth. The timing does not provide per-engine
active cycles or an exclusive stall attribution.

**End-to-end control.** All three arms used the existing 6.878658560 GB int8
panel and the same executable, with fresh server starts and three trials
per phase. `--prefill-tokens 16384` generates a prompt whose reported count
is **12,972 tokens**. Trial one includes first-use cost; trials two and three
are warm. The `weight4` served control confirms that this resident path is
dispatched and affects prefill.

| Served arm | Prefill tok/s, trials 1 / 2 / 3 | Decode tok/s, trials 1 / 2 / 3 | Decode median tok/s | Short-prompt TTFT median, seconds |
| --- | --- | --- | ---: | ---: |
| Original int8 A1 | 594.985 / 704.113 / 703.312 | 32.481 / 33.297 / 33.285 | 33.285 | 0.176604 |
| Four weight copies B | 411.914 / 484.928 / 484.001 | 33.366 / 33.129 / 33.131 | 33.131 | 0.184152 |
| Original int8 A2 | 589.908 / 697.985 / 695.743 | 33.512 / 33.260 / 33.128 | 33.260 | 0.182274 |

Prefill rates use the retained benchmark's actual definition:
`prompt_tokens / elapsed non-streaming request`, with up to four completion
tokens included. Despite the benchmark's introductory docstring, that phase
does not measure long-prompt TTFT separately. Its full request latencies were:

| Served arm | Long-prompt request seconds, trials 1 / 2 / 3 |
| --- | --- |
| Original int8 A1 | 21.802243 / 18.423188 / 18.444170 |
| Four weight copies B | 31.492012 / 26.750365 / 26.801600 |
| Original int8 A2 | 21.989855 / 18.584926 / 18.644815 |

The short-prompt first-trial TTFTs were 1.766355, 1.757346, and 1.716864 s
for A1/B/A2 respectively; all trials are retained in `summary.json`.
Decode remains on the GGUF GPU path and does not consume the resident panel.
These data support no panel-driven decode speed claim. Derivation was not
rerun and the 24-item exact-match battery was not rerun: no new consumer or
numerical format was built, so neither has a new result in this report.

**Storage and depth-five admission.** File sizes checked in this run are:

| Existing cached panel | Bytes | Decimal GB |
| --- | ---: | ---: |
| Int8 | 6,878,658,560 | 6.878658560 |
| Lossless K-style int4 | 4,131,645,440 | 4.131645440 |
| Difference | **2,747,013,120** | **2.747013120** |

That is a 39.935% storage reduction. A linear estimate using the measured
97.5%-suppression effect predicts only **1.07–1.14% of resident elapsed time**
from this byte reduction before adding unpacking, scales, affine terms, or
extra accumulator flushes. This is an explicitly hypothetical DMA-only
estimate, not a served speedup prediction or a bound on every possible
compressed dataflow. A design that also changes local relay or scheduling
would need its own measurement. The measurements do not justify implementing
the strict K32 affine consumer for served speed.

A separate depth-five installation registered successfully, but an actual
eight-token `Say hello.` request returned **HTTP 503 / RESOURCE_EXHAUSTED**:
`retained state leaves insufficient completion capacity; release a checkpoint,
lower max_tokens, or use elastic backing with a larger memory budget`.

| Observed state | Model limit bytes | Model reserved bytes | Model committed bytes | Exchange storage bytes |
| --- | ---: | ---: | ---: | ---: |
| Depth 4, after requests | 52,000,000,000 | 97,643,184,128 | 46,649,802,752 | 7,795,376,128 |
| Depth 5, ready and after rejected request | 52,000,000,000 | 101,938,151,424 | 30,064,771,072 | 7,795,376,128 |

Reservation is not committed memory: depth four already reserves more than
52 GB and serves successfully. The panel resides in the separate fixed
exchange pool, selected by `model.json:79`, while `devices.json:15` limits
the elastic model pool. Saving 2.747 GB in exchange does not directly enlarge
that unchanged model-pool admission budget. Thus this work provides no basis
for claiming depth five becomes viable inside the same 52 GB pool. A compact
consumer could reduce exchange residency, subject to its scratch needs, but
that RAM saving is not implemented; the verified saving today is in the
existing panel file. The exact cache paths are in the command manifests and
the panel-size verification record.

**Why the K-panel still cannot be consumed.** All paths below are relative to
`loom/models/qwen3.8-27b-hybrid/` in the unchanged base:

- `program/resident_ffn.loom:8060` and `:8061` bind `resident_half0` and
  `resident_half1` as two `view<3439329280xi8>` values. This remains the first
  registration incompatibility with the K-panel index.
- `program/resident_ffn.loom:1189`–`:1203` reads and DMA-copies 16,384-byte int8
  weight tiles. The existing `@mkc` definition at `:9` uses signed int8 MMA.
- `program/resident_ffn.loom:1007`–`:1011` zeroes C outside the complete K loop;
  subsequent core calls accumulate across K, losing per-K32 partial results.
- `program/llm.loom:78148` loads the complete int32 result, `:78151` loads one
  column scale, and `:78154` applies it. This cannot apply varying K32 scale
  and minimum terms after those partial sums have been collapsed.

A lossless `resident-q4-k-affine-k32-v1` consumer would need K32 partial dot
products plus the affine correction using matching activation sums, before
combining the partials. Renaming bindings or unpacking codes into this int8
loop cannot implement that contract. A per-K128 symmetric contract would
require a separately derived panel and renewed numerical/quality validation;
it is not the existing lossless panel. The DMA gate does not justify either
consumer rewrite now.

The next concrete performance investigation, if continued, is per-strand
timing around activation copy/wait (`resident_ffn.loom:2095`–`:2097`), relay
acquire/copy/publish (`:2099`–`:2107`), and peer coordination (`:2109`–`:2118`),
with timing-buffer overhead controlled. The measured reason to investigate
that region is the 57.8% residual after core and most input work are removed,
combined with the 22.6% regression from suppressing relay copies. That
combination calls for attribution before changing scheduling; it does not
prove any particular residual cost is removable. No further implementation
is included in this no-go result.

**Reproduction and evidence.** Run from `/devel/tools/hrx-system` with the
caller holding the hardware grants and using the host hardware environment.
This run used the already-held GPU and NPU grants and made no hardware queue
calls. Scripts and inputs were frozen before their long runs. All scratch,
logs, images, and evidence are on persistent project storage.

```sh
export TMPDIR="$PWD/.synagent/scratch/resident-panel-gate/tmp"
cmake --build build-hybrid --target loom-run loom-benchmark -j 6
/home/ilintar/venv/bin/python \
  loom/models/qwen3.8-27b-hybrid/variants/panel-gate/prepare.py \
  --output .synagent/scratch/resident-panel-gate --build "$PWD/build-hybrid"

/home/ilintar/venv/bin/python \
  .synagent/artifacts/resident-panel-gate/clean/run_resident.py \
  --scratch .synagent/scratch/resident-panel-gate \
  --evidence .synagent/artifacts/resident-panel-gate/clean/final-n9216 \
  --install loom/models/qwen3.8-27b-hybrid/.local/install \
  --columns 9216 --observe-pid 114025 \
  full no_weight no_mma no_weight_no_mma input_once input_once_no_mma \
  relay_once weight4 full
/home/ilintar/venv/bin/python \
  .synagent/artifacts/resident-panel-gate/clean/run_resident.py \
  --scratch .synagent/scratch/resident-panel-gate \
  --evidence .synagent/artifacts/resident-panel-gate/clean/final-n8192 \
  --install loom/models/qwen3.8-27b-hybrid/.local/install \
  --columns 8192 --observe-pid 114025 full no_weight full

make -C loom/models/qwen3.8-27b-hybrid stop
make -C loom/models/qwen3.8-27b-hybrid start
/home/ilintar/venv/bin/python \
  .synagent/artifacts/resident-panel-gate/clean/run_served.py \
  --base loom/models/qwen3.8-27b-hybrid \
  --overlay .synagent/scratch/resident-panel-gate/install-weight4 \
  --evidence .synagent/artifacts/resident-panel-gate/clean/served-aba \
  --observe-pid 114025
/home/ilintar/venv/bin/python \
  loom/models/qwen3.8-27b-hybrid/variants/panel-gate/summarize.py \
  .synagent/artifacts/resident-panel-gate/clean
make -C loom/models/qwen3.8-27b-hybrid verify
```

The `install-weight4` overlay was created with `install_overlay.py --source
loom/models/qwen3.8-27b-hybrid/.local/install --output
.synagent/scratch/resident-panel-gate/install-weight4 --resident
.synagent/scratch/resident-panel-gate/weight4.loom`. The depth-five overlay
uses the same command with `--output .../install-depth5 --draft-depth 5`
instead of `--resident`. The admission probe was run through the frozen
copy of `probe_depth.py`, with `--base loom/models/qwen3.8-27b-hybrid
--overlay .synagent/scratch/resident-panel-gate/install-depth5
--evidence .synagent/artifacts/resident-panel-gate/depth5`.

The served command manifest records the exact benchmark command for every
arm, including `--trials 3 --decode-tokens 128 --prefill-tokens 16384`, and
every start/stop command. Native manifests record all executable paths and
buffer bindings, including consecutive reads of the two real panel halves.
Use new output directories for a repeat; do not overwrite this evidence.

Evidence root: `.synagent/artifacts/resident-panel-gate/`.

- `clean/summary.json` and `clean/summary.txt`: final clean results.
- `clean/final-n9216/` and `clean/final-n8192/`: all native logs and commands.
- `clean/served-aba/`: frozen benchmark, all three result JSONs, command
  manifest, server management logs, and one-second audit-process samples.
- `manifest-final.json`: source and native image hashes plus compiler commands.
- `prepare-final.log`: successful diagnostic preparation and eight image builds.
- `depth5/`: before/after pool snapshots, ready registration, rejected request,
  and original-server restoration.
- `clean/master-verify.log`, `clean/final-status.json`, and
  `clean/final-verification.json`: original source integrity and final state.

All performance evidence outside `clean/` is provisional or contaminated and
is excluded, including the unfortunately named root `final-n9216`,
`final-n8192`, `served-aba`, and `summary.json`. The unrelated audit
`embedding_ab.py`, PID 114025, used about eight CPU cores during earlier
runs. It was not altered. It exited before the clean campaign. Every clean
native arm observed it absent before and after execution; served A1/B/A2
recorded respectively **78 / 105 / 79** absent one-second observations and
zero observations of that process running. No builds, trace parsing, or
test suites were run alongside the clean GPU measurements.

**Changed files and checks.** Only new files under `variants/panel-gate/`
are committed:

| File | Purpose |
| --- | --- |
| `prepare.py` | Assert edit-site counts, preserve assembly, emit overlays and native images, build native timing runner, record hashes |
| `runner_body.c` | Load the native resident pipeline through existing HAL and time six complete executions |
| `run_resident.py` | Bind real cached panels, run the isolated arms, record commands, check terminal generations |
| `install_overlay.py` | Create separate installations by symlinking existing assets and copying cards |
| `run_served.py` | Run frozen original / four-copy / original served comparison and restore original |
| `probe_depth.py` | Measure depth-five admission and restore original |
| `summarize.py` | Check completed logs and summarize post-warmup trials |
| `README.md`, `RESULTS.md` | Methodology, commands, findings, and limitations |

Build output returned success for `loom-run`, `loom-benchmark`, the custom
runner, and all eight native images. The final summary checked six successful
invocations per native arm and complete terminal responses; all served
commands returned zero. All 17 entries in the master's `SHA256SUMS` returned
`OK`. No original tracked source or configuration was changed. The original
assembly prefix is byte-identical in every overlay. GGUF assets and panel
files are referenced in place, not copied into scratch installations.

The final server uses
`loom/models/qwen3.8-27b-hybrid/.local/bin/loom-serve`, SHA256
`0ec2182318301d5023393105c41a41ca11d53721bfef61d90eb34211e87c15d6`,
with the original `.local/install/deployment.json` and `devices.json`.
Final status is registration `ready`, request phase `idle`, zero queued and
active requests, and open admission. The durable `make ... start` remains
the original int8 path. No Hub, GitHub, or remote publication was performed.
