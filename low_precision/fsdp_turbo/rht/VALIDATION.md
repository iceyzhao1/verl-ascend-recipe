# A5 unfused RHT validation — 2026-12-14

The reference implementation completed one real Qwen3-30B-A3B/GSM8K training
step on eight Ascend 950 devices. This is a functional smoke result.

Configuration: true MXFP8 E4M3, block 32, RHT Fprop/Dgrad/Wgrad enabled, seed 0,
response limit 6144, five samples per prompt, eager rollout, original-coordinate
parameters, CPU offload retained, pinned-memory allocation disabled. The process
ran as UID:GID 65534:1000. No RHT operator fusion was introduced.

| Evidence | Result |
|---|---:|
| Process exit code | 0 |
| Completed training steps | 1 |
| Actor loss | 0.05304367095 |
| Gradient norm | 0.3725616932 |
| Saved rollout answers | 80 |
| Prompt groups with reward variation | 7 of 16 |
| Mean reward | 0.4749999940 |
| Generation time | 872.1388 s |
| Actor update time | 161.2559 s |
| Weight synchronization time | 11.4675 s |
| Training step time | 1079.3346 s |

Independent logs from all eight training workers contain Dense and MoE forward,
activation-gradient and weight-gradient execution markers. Export and rollout
linear/MoE markers are present. The collector's six acceptance checks passed.
The workload exited by itself; the final device snapshot showed no computing
processes on any of the eight devices.

Before model loading, CPU coordinate checks and real-NPU Dense/GMM numerical
references, empty-expert/token-tail cases, converter, export and rollout hooks
passed; see [README.md](README.md). Installer repeat/restore/reinstall and the
generated dependency patch were checked against local baseline snapshots.

The tested numerical module is from commit `882daca`; later commits add
documentation, supervision, the review patch and evidence tooling. The remote
installation manifest retains source hashes and backups. Raw worker logs and
generated answers are retained in the personal workspace, not published here.

## Boundaries of this result

- One step does not establish multi-step stability, checkpoint restoration or
  consumption of updated weights by a subsequent rollout batch.
- No BF16/old-QAT quality comparison or isolated RHT ablation was performed.
  The measured reward is a smoke observation, not a quality benchmark.
- The initial switch also enables forward RHT in converted Reference modules.
  Training/rollout numerical parity and layer-selection parity require separate
  checks. The existing conversion/export filters were not redesigned.
- Runtime graph execution and RHT both differ from earlier baseline runs. These
  timings do not isolate rotation cost or demonstrate a speedup. FP32 rotation,
  Python expert handling, host synchronization and eager generation remain
  performance limitations of this reference implementation.
- The historical intermittent Cumsum/HCCL faults were not reproduced here;
  their underlying causes have not been established or fixed by this result.

## Evening repeat and output viewer — 2026-12-14

A later one-step repeat exited with code 1 during Reference initialization,
before generation or a training update. The traceback ends at FSDP
`padded_sharded_param.pin_memory()`, then host allocator
`aclrtMallocHostWithCfg` with error 207001. This is a recorded host pinned-memory
allocation failure, not evidence of an external SIGKILL or FP8 matmul failure.
The driver-level reason remains undetermined. Disabling pinned allocation for
Reference while retaining CPU offload is prepared as an explicit override; its
model-level retry is unverified. Other workloads occupied a device after the
failed run exited, and the user requested keeping them and withholding retry.

`rollout_report.py` was checked for grouping, HTML escaping and source labels.
It also rendered the earlier successful run's 80 real answers (16 prompt groups,
38 nonzero rewards, 7 groups with reward variation). These are the earlier
successful run's records, not outputs from the failed evening repeat. The
supervisor now generates an offline HTML report from each saved step JSONL,
without changing the training exit code or reward values.
