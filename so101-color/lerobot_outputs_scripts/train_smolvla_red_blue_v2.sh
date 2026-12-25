#!/bin/bash
# SmolVLA v2: batch 16, 30k steps (~3x the samples of v1), colour-only augmentation (no affine: the
# top camera is fixed, so shifting the image would teach imprecise block positions). ~8 h on RTX 4060 Laptop.
R=local/red_blue_into_tape_20261216_201938
O=$HOME/lerobot_outputs/train/smolvla_red_blue_v2
LOG=$HOME/lerobot_outputs/smolvla_red_blue_v2.log
cd $HOME
$HOME/miniforge3/bin/conda run -n lerobot --no-capture-output lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=$R --dataset.root=$HOME/.cache/huggingface/lerobot/$R \
  --rename_map='{"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --policy.empty_cameras=1 --policy.device=cuda --policy.push_to_hub=false \
  --dataset.image_transforms.enable=true \
  --dataset.image_transforms.tfs='{brightness: {type: ColorJitter, kwargs: {brightness: [0.8, 1.2]}}, contrast: {type: ColorJitter, kwargs: {contrast: [0.8, 1.2]}}, saturation: {type: ColorJitter, kwargs: {saturation: [0.5, 1.5]}}, hue: {type: ColorJitter, kwargs: {hue: [-0.05, 0.05]}}, sharpness: {type: SharpnessJitter, kwargs: {sharpness: [0.5, 1.5]}}}' \
  --batch_size=16 --steps=30000 --save_freq=5000 --log_freq=200 --num_workers=4 \
  --output_dir=$O --job_name=smolvla_red_blue_v2 > $LOG 2>&1
echo "exit code: $?  finished: $(date '+%F %T')" >> $LOG
