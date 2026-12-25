#!/bin/bash
# SmolVLA v3: language model of the VLM unfrozen (train_expert_only=false), vision encoder frozen.
# v2 learned the red/blue instruction only weakly (expert-only training); v3 lets the word "red"/"blue"
# be re-grounded in our scene. batch 8, 30k steps, colour-only augmentation. ~4.6 h, peak VRAM ~5.4 GB.
# Disk: each checkpoint ~3.5 GB, so a side loop strips training_state (optimizer) from all but the newest.
R=local/red_blue_into_tape_20261216_201938
O=$HOME/lerobot_outputs/train/smolvla_red_blue_v3
LOG=$HOME/lerobot_outputs/smolvla_red_blue_v3.log
cd $HOME
$HOME/miniforge3/bin/conda run -n lerobot --no-capture-output lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=$R --dataset.root=$HOME/.cache/huggingface/lerobot/$R \
  --rename_map='{"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --policy.empty_cameras=1 --policy.device=cuda --policy.push_to_hub=false \
  --policy.train_expert_only=false --policy.freeze_vision_encoder=true \
  --dataset.image_transforms.enable=true \
  --dataset.image_transforms.tfs='{brightness: {type: ColorJitter, kwargs: {brightness: [0.8, 1.2]}}, contrast: {type: ColorJitter, kwargs: {contrast: [0.8, 1.2]}}, saturation: {type: ColorJitter, kwargs: {saturation: [0.5, 1.5]}}, hue: {type: ColorJitter, kwargs: {hue: [-0.05, 0.05]}}, sharpness: {type: SharpnessJitter, kwargs: {sharpness: [0.5, 1.5]}}}' \
  --batch_size=8 --steps=30000 --save_freq=5000 --log_freq=200 --num_workers=4 \
  --output_dir=$O --job_name=smolvla_red_blue_v3 > $LOG 2>&1 &
TRAIN=$!
( while kill -0 $TRAIN 2>/dev/null; do
    sleep 120
    newest=$(ls -d $O/checkpoints/[0-9]* 2>/dev/null | sort | tail -1)
    for d in $(ls -d $O/checkpoints/[0-9]* 2>/dev/null); do
      [ "$d" != "$newest" ] && [ -d "$d/training_state" ] && rm -rf "$d/training_state" && echo "stripped $d/training_state" >> $LOG.cleanup
    done
  done ) &
wait $TRAIN
echo "exit code: $?  finished: $(date '+%F %T')" >> $LOG
