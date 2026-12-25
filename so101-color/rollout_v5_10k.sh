#!/bin/bash
# Only the four V5 layouts. --plan-only does not open devices or load weights.
set -eo pipefail
cd "$(dirname "$0")"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate lerobot
export HF_HUB_OFFLINE=1
model="$HOME/lerobot_outputs/train/smolvla_red_blue_v5_fixed/checkpoints/010000/pretrained_model"
out=results_rollout/v5_010000_fixed4
for opt in "$@"; do
  if [[ "$opt" == --voice ]]; then out=results_rollout/v5_010000_voice; fi
done
exec python rollout_color.py --v5-fixed --record-video --seconds 8 \
  --policy-path "$model" --output "$out" \
  --p-coefficient 24 --smooth 7 --blend 15 --replan 25 "$@"
