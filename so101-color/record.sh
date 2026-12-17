#!/bin/bash
# Record red/blue paired episodes on Ubuntu (conda env "lerobot").
#   bash record.sh                 # new dataset
# Keys: → ends the current phase (recording -> reset, reset -> next recording); ← re-record; Esc stop.
# Reset has a 10 min cap, so in practice it waits for →. Recording auto-ends after 60 s.
#   bash record.sh <repo_id>       # resume an existing one, e.g. local/red_blue_into_tape_20261217_140000
#   NUM=5 bash record.sh ...       # record 5 episodes this session (default 20)
set -e
cd "$(dirname "$0")"

FOLLOWER=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79017442-if00
LEADER=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79018724-if00
WRIST=/dev/v4l/by-id/usb-Innomaker_Innomaker-U20CAM-720P_SN0001-video-index0
TOP=/dev/v4l/by-id/usb-046d_HD_Pro_Webcam_C920_6770B85F-video-index0
CAMS="{ wrist: {type: opencv, index_or_path: $WRIST, width: 640, height: 480, fps: 30, fourcc: MJPG, rotation: 180},
        top: {type: opencv, index_or_path: $TOP, width: 640, height: 480, fps: 30, fourcc: MJPG} }"

if [ -n "$1" ]; then
  DATA=(--dataset.repo_id="$1" --dataset.root="$HOME/.cache/huggingface/lerobot/$1" --resume=true)
else
  DATA=(--dataset.repo_id=local/red_blue_into_tape)
fi

python record_color.py \
  --robot.type=so101_follower --robot.id=so101_follower --robot.port=$FOLLOWER \
  --robot.position_p_coefficient=24 --robot.cameras="$CAMS" \
  --teleop.type=so101_leader --teleop.id=so101_leader --teleop.port=$LEADER \
  "${DATA[@]}" \
  --dataset.single_task="set per episode by record_color.py" \
  --dataset.num_episodes=${NUM:-20} --dataset.episode_time_s=60 --dataset.reset_time_s=600 \
  --dataset.push_to_hub=false --display_data=false
