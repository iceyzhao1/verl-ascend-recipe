#!/usr/bin/env bash
# Run inside the prepared container as its normal training user.
set -euo pipefail
if [[ $# -lt 2 ]]; then echo 'Usage: WORK_DIR=/absolute/workspace bash run.sh /absolute/base-launcher.sh {config|smoke|train} [overrides...]'; exit 2; fi
[[ $(id -u) != 0 ]] || { echo 'Use the normal non-root training UID/GID.' >&2; exit 2; }
workspace=${WORK_DIR:?Set WORK_DIR to the prepared personal workspace}
[[ $(realpath "$workspace") == "$workspace" ]] || exit 2
base=$1; shift
mode=$1; shift
final_flags=()
if [[ $mode == config ]]; then mode=smoke; final_flags=(--cfg job --resolve); fi
source "$workspace/enable-env.sh"
export A5_RHT_ENABLE=1 A5_RHT_TARGETS=${A5_RHT_TARGETS:-fprop,dgrad,wgrad} A5_RHT_SEED=${A5_RHT_SEED:-0}
export A5_RHT_WORKSPACE="$workspace"
export A5_RHT_EVIDENCE_DIR=${A5_RHT_EVIDENCE_DIR:-"$workspace/runs/$(date +%Y%m%d-%H%M%S)-rht-evidence"}
mkdir -p "$A5_RHT_EVIDENCE_DIR"
python -c 'import a5_rht; print("RHT_RUNTIME",a5_rht.__file__,sorted(a5_rht.targets()),flush=True)'
exec bash "$base" "$mode" "$@" \
  actor_rollout_ref.rollout.enforce_eager=True \
  "++ray_kwargs.ray_init.runtime_env.env_vars.A5_RHT_ENABLE=\"1\"" \
  "++ray_kwargs.ray_init.runtime_env.env_vars.A5_RHT_TARGETS=\"$A5_RHT_TARGETS\"" \
  "++ray_kwargs.ray_init.runtime_env.env_vars.A5_RHT_SEED=\"$A5_RHT_SEED\"" \
  "++ray_kwargs.ray_init.runtime_env.env_vars.A5_RHT_WORKSPACE=$workspace" \
  "++ray_kwargs.ray_init.runtime_env.env_vars.A5_RHT_EVIDENCE_DIR=$A5_RHT_EVIDENCE_DIR" \
  "${final_flags[@]}"
