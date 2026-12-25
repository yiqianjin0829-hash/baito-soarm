#!/bin/bash
# V4 crop 20k, fixed-position red/blue test. --plan-only never connects to hardware.
set -e
cd "$(dirname "$0")"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate lerobot
export HF_HUB_OFFLINE=1
run="$HOME/lerobot_outputs/train/smolvla_red_blue_v4_crop"
exec python rollout_color.py --position-test \
  --policy-path "$run/checkpoints/020000/pretrained_model" \
  --p-coefficient 24 --smooth 7 --blend 15 --replan 25 "$@"
