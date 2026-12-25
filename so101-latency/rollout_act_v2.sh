#!/bin/bash
# ACT v2 (single block -> tape roll) on the real follower, Ubuntu, with temporal ensembling (smooth, ~30 Hz).
#   bash rollout_act_v2.sh            # 20 s per trial; Enter starts a trial, q + Enter quits
#   SECONDS_PER_TRIAL=30 bash rollout_act_v2.sh
# ACT takes no instruction: it goes for "the block" (trained with one blue block; other colours work,
# several blocks at once do not). Results and jitter analysis go to results_rollout/.
set -e
cd "$(dirname "$0")"
source ~/miniforge3/etc/profile.d/conda.sh && conda activate lerobot
python rollout_jitter.py \
  --policy-path ~/lerobot_outputs/train/act_block_into_tape_v2/checkpoints/last/pretrained_model \
  --follower-port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79017442-if00 \
  --wrist-cam /dev/v4l/by-id/usb-Innomaker_Innomaker-U20CAM-720P_SN0001-video-index0 \
  --top-cam /dev/v4l/by-id/usb-046d_HD_Pro_Webcam_C920_6770B85F-video-index0 \
  --temporal-ensemble 0.01 --p-coefficient 24 --seconds ${SECONDS_PER_TRIAL:-20} "$@"
