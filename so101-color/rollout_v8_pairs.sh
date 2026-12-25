#!/bin/bash
# V8 uses the V7 camera map, home and 16 controlled placements.
set -eo pipefail
cd "$(dirname "$0")"
if [[ $# -lt 1 || $# -gt 2 || ! "$1" =~ ^(10000|15000|20000)$ ||
      ( $# -eq 2 && "$2" != --plan-only && "$2" != --preview-only ) ]]; then
    echo '用法  bash so101-color/rollout_v8_pairs.sh 10000|15000|20000 [--plan-only|--preview-only]' >&2
    exit 2
fi
step="0$1"
shift
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate lerobot
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
model="$HOME/lerobot_outputs/train/smolvla_red_blue_v8_relative/checkpoints/$step/pretrained_model"
out="results_rollout/v8_${step}_pairs"
echo "SmolVLA V8 · $step 步 · $out"
if [[ "${1:-}" != --plan-only ]]; then
    if pgrep -u "$USER" -f '^([^ ]*/)?python[0-9.]* .*train_v8_relative\.py' >/dev/null; then
        echo "V8 训练正在占用 GPU。请在检查点暂停后再运行实机测试。" >&2
        exit 1
    fi
    python -B - "$model" "$step" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not all((p / f).is_file() for f in ("model.safetensors", "v8_relative.json", "v7_position.safetensors", "config.json")):
    raise SystemExit(f"检查点尚未就绪，未连接设备。{p}")
if json.loads((p/"v8_relative.json").read_text())["step"] != int(sys.argv[2]):
    raise SystemExit("模型步数与目录不符，未连接设备。")
PY
fi
exec python -B rollout_color.py --v7 --pairing-test --record-video --seconds 8 \
  --policy-path "$model" --output "$out" \
  --p-coefficient 24 --smooth 7 --blend 15 --replan 25 "$@"
