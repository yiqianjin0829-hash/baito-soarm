#!/bin/bash
# From the repo root: bash so101-color/rollout_v3.sh [--home-only] [--voice]
set -e
cd "$(dirname "$0")"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate lerobot
exec python rollout_color.py \
  --policy-path "$HOME/lerobot_outputs/train/smolvla_red_blue_v3/checkpoints/030000/pretrained_model" \
  --p-coefficient 24 --smooth 7 --blend 15 --replan 25 "$@"
