#!/bin/bash
# V9 uses the V7 home pose and both cameras during inference.
set -eo pipefail
cd "$(dirname "$0")"
steps=${1:-20000}
if [[ $# -gt 0 && "$steps" != --* ]]; then shift; else steps=20000; fi
if [[ ! "$steps" =~ ^(5000|10000|15000|20000)$ ]]; then
    echo '用法  bash so101-color/rollout_v9.sh [5000|10000|15000|20000] [--plan-only]' >&2
    exit 2
fi
printf -v step '%06d' "$steps"
model="$HOME/lerobot_outputs/train/smolvla_red_blue_v9_wrist/checkpoints/$step/pretrained_model"
out="results_rollout/v9_$step"
args=()
for opt in "$@"; do
    case "$opt" in
        --plan-only) args+=("$opt") ;;
        --voice) args+=("$opt"); out="${out}_voice" ;;
        --pairs) args+=(--pairing-test); out="${out}_pairs" ;;
        *) echo "不支持的参数 $opt" >&2; exit 2 ;;
    esac
done
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate lerobot
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
python -B - "$model" "$step" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not all((p / f).is_file() for f in ("model.safetensors", "config.json", "v8_relative.json")):
    raise SystemExit(f"缺少 V9 检查点，未连接设备。{p}")
meta = json.loads((p/"v8_relative.json").read_text())
if meta.get("step") != int(sys.argv[2]) or not meta.get("wrist_dropout"):
    raise SystemExit("V9 检查点配置与所选步数不符，未连接设备。")
PY
echo "SmolVLA V9 · $steps 步 · $out"
exec python -B rollout_color.py --v7 --record-video --seconds 8 \
  --policy-path "$model" --output "$out" \
  --p-coefficient 24 --smooth 7 --blend 15 --replan 25 "${args[@]}"
