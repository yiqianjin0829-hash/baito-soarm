#!/bin/bash
# ACT V2 with both cameras. Use --preview-only or --replay FILE to inspect without torque.
set -eo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate lerobot
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
model="$HOME/lerobot_outputs/train/act_block_into_tape_v2/checkpoints/030000/pretrained_model"
# Pin the laptop microphone even if plugging in the C920 changes the desktop default.
# A later --mic in "$@" still overrides this choice.
mic_args=()
if [[ " $* " == *" --voice "* ]]; then
  builtin_mic=$(LC_ALL=C pactl list sources 2>/dev/null | awk '
    $1 == "Name:" { name = $2 }
    $1 == "Active" && $2 == "Port:" && $3 == "analog-input-internal-mic" { print name; exit }
  ' || true)
  if [[ -n "$builtin_mic" ]]; then mic_args=(--mic "$builtin_mic"); fi
fi
exec python "$here/rollout_color.py" --act-fade --policy-path "$model" --record-video \
  --seconds 12 --hz 30 --p-coefficient 24 --output "$here/results_rollout/act_v2_fade" "${mic_args[@]}" "$@"
