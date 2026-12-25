#!/bin/bash
# Run only inside the remote Job. Its private bucket is mounted at /store.
set -euo pipefail
: "${V7_INPUT:?}" "${V7_RUN:?}"
export V7_ON_HF=1 HF_HUB_OFFLINE=0
export V7_CHECKPOINT_DIR="/store/runs/$V7_RUN"
mkdir -p "$HOME/.cache/huggingface/lerobot/local" "$HOME/lerobot_outputs" /tmp/v7
mkdir -p "$V7_CHECKPOINT_DIR"
echo "Checking private input bundle and storage..."
cd /tmp/v7
cp -r "/store/inputs/$V7_INPUT/." .
sha256sum -c manifest.sha256
mv red_blue_v7_mix "$HOME/.cache/huggingface/lerobot/local/"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install --no-install-recommends -y -qq ffmpeg libglib2.0-0
python -m pip install --no-cache-dir -q -r requirements.txt
python - <<'PY'
import torch, torchcodec, lerobot
if not torch.cuda.is_available():
    raise SystemExit("GPU unavailable")
print("GPU", torch.cuda.get_device_name(), "torch", torch.__version__, "LeRobot", lerobot.__version__)
PY
[[ "$1" == train ]] || exit 2
# Both phases use one allocation. An error during the smoke test aborts the run.
bash train_v5_fixed.sh --v7 --check
bash train_v5_fixed.sh --v7
echo "$V7_INPUT" > "$V7_CHECKPOINT_DIR/SUCCESS"
