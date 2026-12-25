#!/bin/bash
# SmolVLA fine-tune on the red/blue paired dataset (80 episodes). Runs detached; log next to outputs.
R=local/red_blue_into_tape_20261216_201938
O=$HOME/lerobot_outputs/train/smolvla_red_blue_v1
LOG=$HOME/lerobot_outputs/smolvla_red_blue_v1.log
cd $HOME
$HOME/miniforge3/bin/conda run -n lerobot --no-capture-output lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=$R --dataset.root=$HOME/.cache/huggingface/lerobot/$R \
  --rename_map='{"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --policy.empty_cameras=1 --policy.device=cuda --policy.push_to_hub=false \
  --batch_size=8 --steps=20000 --save_freq=5000 --log_freq=200 --num_workers=4 \
  --output_dir=$O --job_name=smolvla_red_blue_v1 > $LOG 2>&1
echo "exit code: $?  finished: $(date '+%F %T')" >> $LOG
