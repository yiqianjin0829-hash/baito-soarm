#!/bin/bash
# V7 full-frame SmolVLA, local inference only.
set -eo pipefail
cd "$(dirname "$0")"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate lerobot
export HF_HUB_OFFLINE=1
model="$HOME/lerobot_outputs/train/smolvla_red_blue_v7_position_hf/checkpoints/020000/pretrained_model"
out=results_rollout/v7_020000
for opt in "$@"; do
  if [[ "$opt" == --voice ]]; then out=results_rollout/v7_020000_voice; fi
done
exec python rollout_color.py --v7 --record-video --seconds 8 \
  --policy-path "$model" --output "$out" \
  --p-coefficient 24 --smooth 7 --blend 15 --replan 25 "$@"
