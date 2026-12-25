#!/bin/bash
# Prepare the mixed dataset once, after the recording session has closed.
set -eo pipefail
cd "$(dirname "$0")"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate lerobot
export HF_HUB_OFFLINE=1
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --check ) ]]; then
    echo "Usage: bash so101-color/train_v7.sh [--check]" >&2
    exit 2
fi
if pgrep -u "$USER" -f '^([^ ]*/)?python[0-9.]* .*record_v5\.py .*--stage v7' >/dev/null; then
    echo "V7 正在录制，等正常结束并断开机械臂后再训练。" >&2
    exit 1
fi
if [[ ! -d "$HOME/.cache/huggingface/lerobot/local/red_blue_v7_mix" ]]; then
    python prepare_v7.py
fi
if [[ ! -f "$HOME/.cache/huggingface/lerobot/local/red_blue_v7_mix/meta/v7_target_xy.npy" ]]; then
    python v7_positions.py
fi
exec bash train_v5_fixed.sh --v7 "$@"
