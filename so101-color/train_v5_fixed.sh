#!/bin/bash
# Full-frame SmolVLA V5. --check exercises the same pipeline for two steps without saving weights.
set -eo pipefail
cd "$(dirname "$0")"
if [[ ${V7_ON_HF:-0} != 1 ]]; then
    source "$HOME/miniforge3/etc/profile.d/conda.sh"
    conda activate lerobot
    export HF_HUB_OFFLINE=1
fi
name=smolvla_red_blue_v5_fixed
repo=local/red_blue_v5_fixed_trim
cuts=v5_cuts.csv
save_freq=5000
trainer=(lerobot-train)
if [[ ${1:-} == --v7 ]]; then
    shift
    name=smolvla_red_blue_v7_position
    trainer=(python -u train_v7_position.py)
    repo=local/red_blue_v7_mix
    cuts=v7_cuts.csv
    save_freq=2500
fi
root="$HOME/.cache/huggingface/lerobot/$repo"
out="$HOME/lerobot_outputs/train/$name"
steps=10000
batch=16
workers=0
if [[ ${V7_ON_HF:-0} == 1 && "$cuts" == v7_cuts.csv ]]; then
    steps=15000
    batch=8
    # Avoid multiprocessing bus errors on containers with a small /dev/shm.
    if (( $(df -k --output=avail /dev/shm | tail -1) >= 2097152 )); then
        workers=4
    fi
fi
log_freq=50
save=true
if [[ $# == 1 && $1 == --check ]]; then
    out="$(mktemp -d "$HOME/lerobot_outputs/smolvla_check_XXXX")/run"
    steps=2
    log_freq=1
    save=false
elif [[ $# != 0 ]]; then
    echo "Usage: bash so101-color/train_v5_fixed.sh [--v7] [--check]" >&2
    exit 2
fi
if [[ -e "$out" || ! -f "$root/meta/$cuts" ]]; then
    echo "检查数据集及输出路径，已有训练不会被覆盖。$root  $out" >&2
    exit 1
fi
mkdir -p "$(dirname "$out")"
echo "日志 ${out}.log"
"${trainer[@]}" \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id="$repo" --dataset.root="$root" \
  --rename_map='{"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --policy.empty_cameras=1 --policy.device=cuda --policy.push_to_hub=false \
  --policy.train_expert_only=true --policy.freeze_vision_encoder=true \
  --dataset.image_transforms.enable=true \
  --dataset.image_transforms.tfs='{brightness: {type: ColorJitter, kwargs: {brightness: [0.8, 1.2]}}, contrast: {type: ColorJitter, kwargs: {contrast: [0.8, 1.2]}}, saturation: {type: ColorJitter, kwargs: {saturation: [0.5, 1.5]}}, hue: {type: ColorJitter, kwargs: {hue: [-0.05, 0.05]}}, sharpness: {type: SharpnessJitter, kwargs: {sharpness: [0.5, 1.5]}}}' \
  --batch_size="$batch" --steps="$steps" --save_freq="$save_freq" --save_checkpoint="$save" --log_freq="$log_freq" --num_workers="$workers" \
  --output_dir="$out" --job_name="$name" 2>&1 | tee "${out}.log"
