#!/usr/bin/env bash
# The selected entry owns the environment, RHT targets and Hydra arguments.
set -euo pipefail
workspace=${WORK_DIR:?Set WORK_DIR to the prepared personal workspace}
[[ $(id -u) != 0 && $(realpath "$workspace") == "$workspace" ]] || exit 2
if (( $# < 2 )) || [[ $2 != config && $2 != run ]]; then
  echo 'Usage: bash run.sh /absolute/workspace/scripts/run_..._rht_....sh config|run [args...]' >&2
  exit 2
fi
entry=$1
shift
[[ -f $entry && $(realpath "$entry") == "$entry" && $(dirname "$entry") == "$workspace/scripts" ]] || exit 2
case "$entry" in
  */run_*_rht_*_smoke.sh|*/run_*_rht_*_resume.sh) ;;
  *) echo 'Select an RHT entry under scripts/' >&2; exit 2 ;;
esac
exec bash "$entry" "$@"
