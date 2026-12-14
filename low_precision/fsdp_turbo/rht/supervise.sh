#!/usr/bin/env bash
set -euo pipefail
workspace=${WORK_DIR:?Set WORK_DIR}
source "$workspace/enable-env.sh"
case_dir="$workspace/runs/$(date +%Y%m%d-%H%M%S)-supervised-rht-$$"
mkdir -p "$case_dir"
printf '%s\n' "$case_dir" > "$workspace/logs/supervised-rht.latest"
export HYDRA_FULL_ERROR=1
export A5_RHT_EVIDENCE_DIR="$case_dir/rht-evidence"
unset A5_DEBUG_REF_INIT_ONLY A5_DEBUG_REF_MARKERS
set +e
timeout --signal=TERM --kill-after=45s "${A5_RHT_TIMEOUT_SECONDS:-1800}s" \
  bash "$(dirname "$0")/run.sh" "$workspace/launch/launch-a5-qwen3-mxfp8.sh" smoke "$@" > "$case_dir/console.log" 2>&1
rc=$?
set -e
printf '%s\n' "$rc" > "$case_dir/exit.code"
printf 'RHT_SUPERVISED_EXIT=%s\n' "$rc"
if python "$(dirname "$0")/rollout_report.py" --case "$case_dir" > "$case_dir/rollout-report.log" 2>&1; then
  cat "$case_dir/rollout-report.log"
else
  printf 'Rollout report unavailable; see %s/rollout-report.log\n' "$case_dir"
fi
exit "$rc"
