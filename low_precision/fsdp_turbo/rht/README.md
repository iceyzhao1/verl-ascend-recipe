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
every edit and records `artifacts/rht-install.json`. It links the venv directly to this Git checkout. Keep the RHT branch checked out and restart workers after updates.

```bash
export WORK_DIR=/home/z00912822/fsdp-workspace
source "$WORK_DIR/scripts/env/enable-env.sh"
rht="$WORK_DIR/code/verl-ascend-recipe/low_precision/fsdp_turbo/rht"
python "$rht"/install.py --workspace "$WORK_DIR"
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
python -c 'import a5_rht; print(a5_rht.__file__)'
python "$rht"/test_reference.py
```

The default test runs on CPU. Add `--device npu:0` only for an allocated device.
Combined checks include original-coordinate gradients with a quantization-free CPU
reference, real-NPU QDQ references, independent per-expert matmul comparisons,
empty experts, token tails, module conversion, export, and rollout hooks.
The reference tests do not demonstrate model quality or multi-step stability.

## Run through an existing launcher

Inside the prepared container as the normal training user:

```bash
entry="$WORK_DIR/scripts/run_A5_184_qwen3_30b_a3b_fsdp_turbo_mxfp8w8a8_mxfp8w8a8_rht_fdw_gsm8k_smoke.sh"
bash "$rht/run.sh" "$entry" config
```

Use the target machine's prepared entry. The entry sets the RHT flags and Ray
environment. Both wrappers require an explicit action. Only `run` launches work.
For a fresh supervised training smoke, use `supervise.sh` with the same arguments.
It requires a new output directory under `outputs/` and defaults to a timeout of
1800 seconds. Set `A5_RHT_TIMEOUT_SECONDS` to change it. The supervisor writes
`supervisor.log` and `supervisor.exit` at the experiment root. Training logs
remain under `logs/<session>/`. Set `case_dir` to the printed output path.

Each worker reports first-use `A5_RHT_EXEC` markers. `A5_RHT_EVIDENCE_DIR`
stores process-level branch counts on clean interpreter shutdown; forced-killed
workers may not flush them, so also retain independent worker logs. A final
weight sync does not prove the next rollout consumes the new weights: validate
that with another batch before claiming cross-step correctness.

The personal base launcher already enables `trainer.rollout_data_dir`. After a
supervised run, `rollout_report.py` renders each saved `rollouts/<step>.jsonl`
as `rollouts/<step>.html`. Open the HTML to inspect prompts, complete answers,
ground truth and original reward scores, grouped by prompt. Reports use no
external resources and do not rerun inference or alter rewards. The supervisor
prints the HTML path; report failures do not change the training exit code.
For a different base launcher, explicitly enable `trainer.rollout_data_dir`.

```bash
python "$rht"/rollout_report.py --case "$case_dir"
```

If Reference initialization fails specifically at FSDP `pin_memory()` with
`aclrtMallocHostWithCfg` / 207001, the same CPU-offload setting used by the
prepared Actor can be selected for Reference with this explicit override:

```bash
# Append to the run.sh invocation; keeps CPU offload, disables pinned allocation.
++actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.pin_memory=False
```

This override passed Actor/Reference initialization in the reserved evening
retry. It does not control vLLM's separate CaMem sleep backup allocation.

If the traceback instead points to `CaMemAllocator.sleep()` allocating a CPU
backup with `pin_memory=True`, this pinned stack supports a separate opt-in
compatibility patch:

```bash
python "$rht"/install_host_offload.py --workspace "$WORK_DIR"
```

Set `A5_CAMEM_PIN_MEMORY=0` in the entry and in Ray worker environment variables.
Both the launcher environment and Ray worker environment must receive the
switch. The patch defaults to upstream pinned allocation unless explicitly
disabled. It preserves weight backup/restore and CPU offload; only host memory
allocation changes. It checks the exact supported CaMem source hash and saves
a backup/manifest. Restore with the same installer plus `--restore` after the
workload exits. This is a host-allocation workaround, not a proven driver fix
or an RHT numerical change. See [validation notes](VALIDATION.md).

After the supervised run exits, collect its result using the matching Ray
session log directory (do not mix in logs from earlier runs):

```bash
python "$rht"/collect.py --case "$case_dir" \
  --ray-log-dir /path/to/matching-ray-session/logs
```

The collector writes `rht-acceptance.json`. It requires a successful exit,
completed training step, finite nonzero gradient, saved rollout, within-prompt
reward variation, and execution markers for training, export and generation.
These checks establish a functional smoke result, not model-quality parity.

## Roll back

```bash
python "$rht"/install.py --workspace "$WORK_DIR" --restore
```

Restore first verifies installed and backup hashes to avoid overwriting unrelated
changes. The Git checkout and .pth remain; restored source has no hooks.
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
