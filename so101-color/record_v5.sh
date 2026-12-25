#!/bin/bash
# See results/v5_recording.md. Only the default recording mode connects to the arms.
set -e
cd "$(dirname "$0")"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate lerobot
export HF_HUB_OFFLINE=1
exec python record_v5.py "$@"
