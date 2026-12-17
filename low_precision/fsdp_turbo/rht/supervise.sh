#!/usr/bin/env bash
# Supervise one fresh training smoke. The launcher owns its session logs.
set -euo pipefail
workspace=${WORK_DIR:?Set WORK_DIR}
here=$(dirname "$(realpath "$0")")
if (( $# < 2 )) || [[ $1 != *_smoke.sh || $1 == *_rollout_probe_* ]]; then
  echo 'Usage: bash supervise.sh /absolute/path/to/RHT_smoke.sh config|run [overrides...]' >&2
  exit 2
fi
if [[ $2 == config ]]; then exec bash "$here/run.sh" "$@"; fi
[[ $2 == run && $(id -u) != 0 && $(realpath "$workspace") == "$workspace" ]] || exit 2
name=$(basename "$1" .sh)
export RUN_ROOT=${RUN_ROOT:-"$workspace/outputs/${name#run_}_$(date -u +%Y%m%dT%H%M%SZ)-$$"}
[[ $(realpath -m "$RUN_ROOT") == "$RUN_ROOT" && $(dirname "$RUN_ROOT") == "$workspace/outputs" ]] || exit 2
mkdir "$RUN_ROOT"
export HYDRA_FULL_ERROR=1
unset A5_DEBUG_REF_INIT_ONLY A5_DEBUG_REF_MARKERS
echo "Output: $RUN_ROOT"
rc=0
timeout --signal=TERM --kill-after=45s "${A5_RHT_TIMEOUT_SECONDS:-1800}s" \
  bash "$here/run.sh" "$@" > "$RUN_ROOT/supervisor.log" 2>&1 || rc=$?
printf '%s\n' "$rc" > "$RUN_ROOT/supervisor.exit"
echo "RHT_SUPERVISED_EXIT=$rc"
if [[ -f $RUN_ROOT/exit.code ]]; then
  "$workspace/.venv/bin/python" -B "$here/rollout_report.py" --case "$RUN_ROOT" \
    > "$RUN_ROOT/rollout-report.log" 2>&1 || echo "Check $RUN_ROOT/rollout-report.log" >&2
  cat "$RUN_ROOT/rollout-report.log" || :
fi
exit "$rc"
