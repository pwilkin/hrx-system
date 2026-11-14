# Resident panel bandwidth gate

These diagnostics test whether reducing external weight-panel traffic can
accelerate the existing int8 resident FFN. They do not implement a new numerical
format. The master program, original deployment, and MMA assembly remain intact.
Results and the decision are recorded in `RESULTS.md`.

`prepare.py` verifies the number of edited sites, preserves the original assembly
prefix byte for byte, emits separate sources, compiles native XDNA images, and
builds a small timing runner against the existing build's HAL libraries. It
reuses the original `loom-run` argument parsers and adds `runner_body.c`; it does
not modify that tool. The native loader is needed because the generic runner's
function query and live provider selection do not accept this resident pipeline.

Every isolated invocation executes the same 32-worker, 256-generation resident
program: 64 layers, gate/up, two activation banks, K5120, and either N8192 or
N9216. The request buffer pre-admits all generations, so this is service time
with GPU request gaps removed. Both halves of the real cached int8 panel are
loaded using consecutive raw-file reads. Activations are ones. Panel upload,
native compilation, allocation, and final readback are outside timing.
The runner measures submission through completion with `CLOCK_MONOTONIC_RAW`.
It emits six trials; trial zero is warmup. Responses must reach generation 256.

| Variant | Intervention | Numerical use |
| --- | --- | --- |
| `full` | Original program | Baseline |
| `weight4` | Three redundant, separately waited weight copies before the original input-copy group | Preserves arithmetic; can serve |
| `no_weight` | Load weights only on K-panel zero of each output tile: 1 of 40 transfers | Timing ablation; incorrect weights on the remaining K panels |
| `no_mma` | Remove the 32 `@mkc` call sites while retaining dataflow | Timing ablation; zero outputs |
| `no_weight_no_mma` | Combine those interventions | Timing ablation |
| `input_once` | Load weights and activations only on K-panel zero; keep relay and output traffic | Timing ablation |
| `input_once_no_mma` | Combine input reduction with omitted core calls | Residual relay, protocol, output, and control cost |
| `relay_once` | Perform each of the 14 weight-relay copy loops only on K-panel zero; keep every channel handshake | Timing ablation of local relay instructions |

The reduced-input variants remove 97.5% of the relevant external input bytes,
not 100%. They keep the same MMA body and call count unless explicitly named
`no_mma`. Their answers are not model-quality results. Removing input work and
removing compute work change overlap, so their time savings must not be added
or described as disjoint hardware-counter percentages. The `weight4` control
also adds DMA submissions and waits; its slope is not a pure bandwidth estimate.

From the repository root, with the caller holding the required hardware grants:

```sh
export TMPDIR="$PWD/.synagent/scratch/resident-panel-gate/tmp"
mkdir -p "$TMPDIR"
cmake --build build-hybrid --target loom-run -j 6
/home/ilintar/venv/bin/python \
  loom/models/qwen3.8-27b-hybrid/variants/panel-gate/prepare.py \
  --output .synagent/scratch/resident-panel-gate \
  --build "$PWD/build-hybrid"
/home/ilintar/venv/bin/python \
  loom/models/qwen3.8-27b-hybrid/variants/panel-gate/run_resident.py \
  --scratch .synagent/scratch/resident-panel-gate \
  --evidence .synagent/artifacts/resident-panel-gate/repeat \
  --install loom/models/qwen3.8-27b-hybrid/.local/install \
  --columns 9216 full no_weight no_mma input_once input_once_no_mma full
```

Hardware commands require the authorized host environment on sandboxed agents.
The scripts do not call `hardware_queue`. Run builds and analysis between timing
blocks. Freeze scripts before starting long runs.

`install_overlay.py` creates separate installations whose assets are symlinks
and whose cards are private copies. `run_served.py` runs the retained three-trial
benchmark in original / redundant-weight-DMA / original order and leaves the
original serving. `probe_depth.py` tests an already-created depth-five overlay's
admission, records status and HTTP response, then restores the original.
Neither script uploads or modifies published content. Use `--observe-pid` on
the served runner to retain a suspected competing CPU process's state and ticks.
