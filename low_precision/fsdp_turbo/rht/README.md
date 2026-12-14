# Unfused RHT for the pinned MXFP8 recipe

This opt-in reference implementation applies deterministic 32-element block
Hadamard/sign rotations **before** MXFP8 quantization. Dense and MoE Fprop,
Dgrad and Wgrad retain real FP8 matmul. Parameters stay in original coordinates.
The exporter and vLLM activation path share the same forward rotation.

One real eight-device Qwen3/GSM8K step completed with finite nonzero gradients;
see [validation results and limits](VALIDATION.md).

中文改动说明：[这次 RHT 是怎么改进去的](IMPLEMENTATION.zh-CN.md)。

## Scope

- E4M3, block size 32, JIT quantization; low-precision AllGather must be off.
- `A5_RHT_ENABLE=1` opts in; without it the installed hooks use the original path.
- `A5_RHT_TARGETS=fprop,dgrad,wgrad` selects rotations independently.
- The initial opt-in is process-wide: converted Reference modules also use
  forward RHT. There is no separate per-role switch in this reference version.
- MoE Wgrad pads and rotates paired token segments **within each expert**.
- RHT matrices use the historical CPU generator, normalized Hadamard and column
  sign multiplication. Rotation computes in FP32, then returns the input dtype.
- Backward prepares each GEMM from original-coordinate operands. It does not
  differentiate the discrete quantizer; this is the intended low-precision
  gradient approximation used by the historical implementation.
- The vLLM GMM/SwiGLU/quant path is split while enabled. No new fused kernel is
  provided. Use eager rollout for initial verification.

## Install into an existing personal workspace

Use the Python interpreter from the prepared venv and the normal training UID.
All source realpaths and the venv must remain inside `WORK_DIR`. This installer
checks exact supported source hashes, backs up the existing files, syntax-checks
every edit and records `artifacts/rht-install.json`. It installs no dependencies.

```bash
source "$WORK_DIR/enable-env.sh"
python /path/to/this/directory/install.py --workspace "$WORK_DIR"
```

The supported hashes correspond to the recipe's pinned dependencies plus its
ModelSlim expert-template patch. Unknown variants are rejected, not overwritten.
The existing QKV shard mapping fix is not modified. Existing environment fixes
and training configuration are preserved.

`dependency-hooks.patch` shows the four dependency edits for review. It is
generated from the same transforms as `install.py`; use the installer so source
hash checks and backups are retained. Re-running the installer checks installed
hashes; restoring archives its manifest so installation can be repeated.

## Validate before loading a model

```bash
export A5_RHT_ENABLE=1 A5_RHT_WORKSPACE="$WORK_DIR"
python /path/to/this/directory/test_reference.py --device npu:0
```

Checks include original-coordinate gradients with a quantization-free CPU
reference, real-NPU QDQ references, independent per-expert matmul comparisons,
empty experts, token tails, module conversion, export, and rollout hooks.
The reference tests do not demonstrate model quality or multi-step stability.

## Run through an existing launcher

Inside the prepared container as the normal training user:

```bash
WORK_DIR=/absolute/personal/workspace bash /path/to/this/directory/run.sh \
  /absolute/personal/workspace/launch/launch-a5-qwen3-mxfp8.sh smoke
```

Each worker reports first-use `A5_RHT_EXEC` markers. `A5_RHT_EVIDENCE_DIR`
stores process-level branch counts on clean interpreter shutdown; forced-killed
workers may not flush them, so also retain independent worker logs. A final
weight sync does not prove the next rollout consumes the new weights: validate
that with another batch before claiming cross-step correctness.

After the supervised run exits, collect its result using the matching Ray
session log directory (do not mix in logs from earlier runs):

```bash
python /path/to/this/directory/collect.py --case /path/to/supervised-run \
  --ray-log-dir /path/to/matching-ray-session/logs
```

The collector writes `rht-acceptance.json`. It requires a successful exit,
completed training step, finite nonzero gradient, saved rollout, within-prompt
reward variation, and execution markers for training, export and generation.
These checks establish a functional smoke result, not model-quality parity.

## Roll back

```bash
python /path/to/this/directory/install.py --workspace "$WORK_DIR" --restore
```

Restore first verifies installed and backup hashes to avoid overwriting unrelated
changes. The inert runtime module/.pth may remain; restored source has no hooks.
Do not enable RHT in a baseline run.

## Performance and validation limits

FP32 block matmul, Python expert-segment handling and extra quantization are
reference choices. They can add memory traffic, host synchronization and latency.
No end-to-end speedup or accuracy benefit is claimed. Scaling/rounding and
training-versus-rollout numerical parity must be checked on the target stack.
Existing intermittent device/runtime faults remain separate from RHT validation.

### First NPU reference checks

On the pinned A5 stack, Dense Fprop/Dgrad/Wgrad relative L2 errors against
independent FP32 dequantized-product references were 0.0016324 / 0.0016302 /
0.0016507. Three-expert GMM comparisons (including an empty expert and token
tails) matched separate per-expert Dense computations in all three paths.
CPU coordinate checks and exporter/rollout hook checks passed. Full-model
rollout/training validation is recorded separately and is not implied by these
single-layer results.
