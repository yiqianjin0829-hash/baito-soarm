#!/bin/bash
# Only the explicit --train and --resume modes run the long job.
set -eo pipefail
cd "$(dirname "$0")"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate lerobot
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
unset V8_CHECK V7_CHECKPOINT_DIR V8_PAUSE_AT
name=smolvla_red_blue_v8_relative
version=v8
trainer=train_v8_relative.py
if [[ "${1:-}" == --v9 ]]; then
    shift
    name=smolvla_red_blue_v9_wrist
    version=v9
    trainer=train_v9_wrist.py
fi
repo=local/red_blue_v8_mix
root="$HOME/.cache/huggingface/lerobot/$repo"
out="$HOME/lerobot_outputs/train/$name"
steps=20000
freq=5000
workers=2
if [[ $# -eq 3 && "$1" =~ ^--(train|resume)$ && "$2" == --until && "$3" =~ ^(10000|15000)$ ]]; then
    export V8_PAUSE_AT="$3"
    echo "完整计划 20000 步，将在第 $3 步保存完成后退出并释放显存。"
elif [[ $# -ne 1 || ! "$1" =~ ^--(check|train|resume)$ ]]; then
    echo "用法  bash so101-color/train_${version}.sh --check | --train | --resume  [--until 10000|15000]"
    exit 2
fi
if [[ ! -f "$root/meta/v7_target_xy.npy" ]]; then
    echo "缺少 V8 数据集 $root"; exit 1
fi
mkdir -p "$(dirname "$out")"
if [[ "$1" == --check ]]; then
    export V8_CHECK=1
    tmp=$(mktemp -d "$HOME/lerobot_outputs/$version-check-XXXXXXXX")
    trap 'rm -rf -- "$tmp"' EXIT
    out="$tmp/run"
    steps=50
    freq=50
    log="$HOME/lerobot_outputs/$version-check-$(date +%Y%m%d-%H%M%S).log"
elif [[ "$1" == --train && -e "$out" ]]; then
    echo "已存在 $out，未覆盖。用 --resume 从最近一次保存继续。"; exit 1
else
    log="${out}.log"
fi
echo "日志 $log"
function resume_local_training() {
    local checkpoint="$out/checkpoints/last"
    local config="$checkpoint/pretrained_model/train_config.json"
    if [[ ! -f "$config" || ! -f "$checkpoint/pretrained_model/v8_relative.json" || ! -f "$checkpoint/training_state/optimizer_state.safetensors" ]]; then
        echo "未找到可恢复的 $version 训练状态 $checkpoint"; return 1
    fi
    python -Bu "$trainer" --config_path="$config" --resume=true "$@" 2>&1 | tee -a "$log"
}
if [[ "$1" == --resume ]]; then
    resume_local_training
    exit 0
fi
python -Bu "$trainer" \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id="$repo" --dataset.root="$root" \
  --rename_map='{"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --policy.empty_cameras=1 --policy.device=cuda --policy.push_to_hub=false \
  --policy.train_expert_only=true --policy.freeze_vision_encoder=true \
  --dataset.image_transforms.enable=true \
  --dataset.image_transforms.tfs='{brightness: {type: ColorJitter, kwargs: {brightness: [0.8, 1.2]}}, contrast: {type: ColorJitter, kwargs: {contrast: [0.8, 1.2]}}, saturation: {type: ColorJitter, kwargs: {saturation: [0.5, 1.5]}}, hue: {type: ColorJitter, kwargs: {hue: [-0.05, 0.05]}}, sharpness: {type: SharpnessJitter, kwargs: {sharpness: [0.5, 1.5]}}}' \
  --batch_size=16 --steps="$steps" --save_freq="$freq" --save_checkpoint=true --log_freq=50 --num_workers="$workers" \
  --output_dir="$out" --job_name="$name" 2>&1 | tee -a "$log"
if [[ "$1" == --check ]]; then
    resume_local_training --steps=52 --save_checkpoint=false
    echo "本地短测通过，临时模型将自动清理。"
fi
