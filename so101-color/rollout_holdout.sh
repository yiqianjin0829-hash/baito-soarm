#!/bin/bash
# Same held-out layouts and motion settings for both local 20k policies.
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -lt 1 || $# -gt 2 || ! "$1" =~ ^v[78]$ ||
      ( $# -eq 2 && "$2" != --plan-only && "$2" != --preview-only ) ]]; then
    echo '用法  bash so101-color/rollout_holdout.sh v8|v7 [--plan-only|--preview-only]' >&2
    exit 2
fi
out="results_rollout/${1}_020000_holdout"
case "$1" in
    v8) run=(rollout_v8.sh 20000) ;;
    v7) run=(rollout_v7_20k.sh) ;;
esac
shift
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
exec bash "${run[@]}" --holdout-test --output "$out" "$@"
