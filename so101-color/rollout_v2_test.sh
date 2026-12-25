#!/bin/bash
# Same plan and controller as V4, with the original full-frame V2 model.
set -e
cd "$(dirname "$0")"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate lerobot
export HF_HUB_OFFLINE=1
run="$HOME/lerobot_outputs/train/smolvla_red_blue_v2"
exec python rollout_color.py --position-test --position-view full --record-video \
  --policy-path "$run/checkpoints/030000/pretrained_model" \
  --output results_rollout/v2_30k_fixed16 \
  --p-coefficient 24 --smooth 7 --blend 15 --replan 25 "$@"
