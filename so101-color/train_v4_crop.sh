#!/bin/bash
# SmolVLA v2 control with only the top camera cropped. Keep wrist at full frame.
set -e
cd "$(dirname "$0")"
name=smolvla_red_blue_v4_crop
repo=local/red_blue_into_tape_20261216_201938
out="$HOME/lerobot_outputs/train/$name"
log="$HOME/lerobot_outputs/$name.log"
mkdir -p "$(dirname "$out")"
if [[ -e "$out" || -e "${out}_smolvla_patch.json" ]]; then
    echo "已有同名训练或裁剪配置，未覆盖 $out" >&2
    exit 1
fi
exec >> "$log" 2>&1
trap 'echo "exit code: $?  finished: $(date -Is)"' EXIT
echo "Queued $(date -Is)"
# Avoid competing for GPU time with a live robot control loop.
if pgrep -afu "$USER" '^([^ ]*/)?python[0-9.]* ([^ ]*/)?rollout_(jitter|color)\.py( |$)'; then
    echo 'Waiting for real robot rollout to exit before starting training.'
    while pgrep -fu "$USER" '^([^ ]*/)?python[0-9.]* ([^ ]*/)?rollout_(jitter|color)\.py( |$)' >/dev/null; do
        sleep 5
    done
fi
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate lerobot
export HF_HUB_OFFLINE=1
echo "Starting $name $(date -Is)"
python -u train_patched.py --crop=110,110,320,320 \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id="$repo" --dataset.root="$HOME/.cache/huggingface/lerobot/$repo" \
  --rename_map='{"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --policy.empty_cameras=1 --policy.device=cuda --policy.push_to_hub=false \
  --policy.train_expert_only=true --policy.freeze_vision_encoder=true \
  --dataset.image_transforms.enable=true \
  --dataset.image_transforms.tfs='{brightness: {type: ColorJitter, kwargs: {brightness: [0.8, 1.2]}}, contrast: {type: ColorJitter, kwargs: {contrast: [0.8, 1.2]}}, saturation: {type: ColorJitter, kwargs: {saturation: [0.5, 1.5]}}, hue: {type: ColorJitter, kwargs: {hue: [-0.05, 0.05]}}, sharpness: {type: SharpnessJitter, kwargs: {sharpness: [0.5, 1.5]}}}' \
  --batch_size=16 --steps=30000 --save_freq=10000 --log_freq=50 --num_workers=4 \
  --output_dir="$out" --job_name="$name"
