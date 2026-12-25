#!/bin/bash
# V8 (relative position supervision) on the real robot, same settings as the V7 runs. Local inference only.
#   bash rollout_v8.sh 10000 --pairs     # guided 16-trial pairing test (same table as the 20k run)
#   bash rollout_v8.sh 15000             # free placement, keyboard r/b
# Extra options (--voice, --plan-only ...) are passed on. Each checkpoint has its own output directory.
set -eo pipefail
cd "$(dirname "$0")"
[[ "$1" =~ ^[0-9]+$ ]] || { echo "用法: bash rollout_v8.sh 10000|15000|20000 [--pairs] [其他选项]" >&2; exit 2; }
step=$(printf %06d "$((10#$1))"); shift
model="$HOME/lerobot_outputs/train/smolvla_red_blue_v8_relative/checkpoints/$step/pretrained_model"
[[ -f "$model/model.safetensors" ]] || { echo "本地没有这个存档: $model" >&2; exit 1; }
out=results_rollout/v8_$step
args=()
for opt in "$@"; do
  case "$opt" in
    --pairs) args+=(--pairing-test); out=results_rollout/v8_${step}_pairs ;;
    --voice) args+=("$opt"); out=results_rollout/v8_${step}_voice ;;
    *) args+=("$opt") ;;
  esac
done
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate lerobot
export HF_HUB_OFFLINE=1
exec python rollout_color.py --v7 --record-video --seconds 8 \
  --policy-path "$model" --output "$out" \
  --p-coefficient 24 --smooth 7 --blend 15 --replan 25 "${args[@]}"
