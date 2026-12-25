#!/bin/bash
# SmolVLA v4: top camera cropped to the table (blocks ~2x larger in the 512x512 model input) and the vision
# encoder + connector unfrozen, language model frozen (so101-color/smolvla_patch.py via train_patched.py).
# Why: offline, v2/v3 do follow red/blue (turn the right way in 29/29 separated pairs, flip when the block
# colours are swapped in the image), but they localise the block poorly: on the real top images the predicted
# turn is only ~0.4 of the needed one and drifts to the table centre; v2 on the real robot mostly closed on air.
# Batch 8 OOMs on 8 GB (vision activations), so batch 4 x gradient accumulation 2. A "step" below is one
# micro-batch of 4: 60000 steps = 30000 optimizer updates = 240k samples, same as v3. Measured ~2 step/s,
# peak ~6.9 GB -> about 8.5 h. Do NOT run check_language.py / watch_checkpoints.sh on the GPU while this
# trains (not enough VRAM left); check the checkpoints afterwards.
# Disk: each checkpoint ~0.9 GB model + ~0.8 GB optimizer; a side loop strips the optimizer from all but the newest.
#   setsid nohup bash ~/lerobot_outputs/scripts/train_smolvla_red_blue_v4.sh > /dev/null 2>&1 &
R=local/red_blue_into_tape_20261216_201938
O=$HOME/lerobot_outputs/train/smolvla_red_blue_v4
LOG=$HOME/lerobot_outputs/smolvla_red_blue_v4.log
cd $HOME/baito-soarm/so101-color
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$HOME/miniforge3/bin/conda run -n lerobot --no-capture-output python train_patched.py --vision-only \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=$R --dataset.root=$HOME/.cache/huggingface/lerobot/$R \
  --rename_map='{"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --policy.empty_cameras=1 --policy.device=cuda --policy.push_to_hub=false \
  --policy.train_expert_only=false --policy.freeze_vision_encoder=false \
  --accelerator.gradient_accumulation.steps=2 \
  --dataset.image_transforms.enable=true \
  --dataset.image_transforms.tfs='{brightness: {type: ColorJitter, kwargs: {brightness: [0.8, 1.2]}}, contrast: {type: ColorJitter, kwargs: {contrast: [0.8, 1.2]}}, saturation: {type: ColorJitter, kwargs: {saturation: [0.5, 1.5]}}, hue: {type: ColorJitter, kwargs: {hue: [-0.05, 0.05]}}, sharpness: {type: SharpnessJitter, kwargs: {sharpness: [0.5, 1.5]}}}' \
  --batch_size=4 --steps=60000 --save_freq=10000 --log_freq=200 --num_workers=4 \
  --output_dir=$O --job_name=smolvla_red_blue_v4 > $LOG 2>&1 &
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
