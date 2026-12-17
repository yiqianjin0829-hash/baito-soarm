#!/bin/bash
# SmolVLA red/blue on the real follower with Real-Time Chunking (smooth: next chunk is inferred while
# the current one plays, and is inpainted to join it). Interactive: the arm does NOT move until /start.
#   bash rollout_rtc.sh [policy_dir] [red|blue]
# Commands typed in the terminal:
#   /start                                          run the policy
#   /subtask Put the blue block into the tape roll  switch colour (exact training sentences only)
#   /reset                                          back to the start pose, wait
#   /stop                                           quit
# Tuning: HORIZON (RTC execution_horizon, default 10), THRESH (queue_threshold, default 30).
set -e
cd "$(dirname "$0")"
POLICY=${1:-$HOME/lerobot_outputs/train/smolvla_red_blue_v1/checkpoints/last/pretrained_model}
COLOR=${2:-red}

FOLLOWER=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79017442-if00
WRIST=/dev/v4l/by-id/usb-Innomaker_Innomaker-U20CAM-720P_SN0001-video-index0
TOP=/dev/v4l/by-id/usb-046d_HD_Pro_Webcam_C920_6770B85F-video-index0
CAMS="{ wrist: {type: opencv, index_or_path: $WRIST, width: 640, height: 480, fps: 30, fourcc: MJPG, rotation: 180},
        top: {type: opencv, index_or_path: $TOP, width: 640, height: 480, fps: 30, fourcc: MJPG} }"

echo "red : Put the red block into the tape roll"
echo "blue: Put the blue block into the tape roll"
ARGS=(
  --strategy.type=base --interactive=true
  --policy.path="$POLICY" --policy.device=cuda
  --rename_map='{"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}'
  --robot.type=so101_follower --robot.id=so101_follower --robot.port=$FOLLOWER
  --robot.position_p_coefficient=24 --robot.cameras="$CAMS"
  --inference.type=rtc --inference.rtc.execution_horizon=${HORIZON:-10} --inference.queue_threshold=${THRESH:-30}
  --task="Put the $COLOR block into the tape roll" --fps=30
)
if [ -n "$DRY" ]; then printf '%s\0' "${ARGS[@]}"; exit; fi   # DRY=1: dump args (NUL-separated) for checking
lerobot-rollout "${ARGS[@]}"
