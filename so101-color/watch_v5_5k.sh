#!/bin/bash
# One-shot, local-only evaluation. Never start a robot or upload results.
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python="$HOME/miniforge3/envs/lerobot/bin/python"
runs="$HOME/lerobot_outputs/train"
base="$runs/smolvla_red_blue_v5_fixed/checkpoints"
ckpt="$base/005000"
act="$runs/act_block_into_tape_v2/checkpoints/030000/pretrained_model"
out="results/v5_005000"
mkdir -p "$out"
exec 9>"$out/.lock"
flock -n 9 || exit 0
exec >> "$out/watch.log" 2>&1
echo "$(date -Is) Waiting for $ckpt"
ready() {
    # LeRobot updates the last symlink only after all weights and processors are saved.
    [[ -L "$base/last" && -s "$ckpt/pretrained_model/model.safetensors" &&
       -s "$ckpt/pretrained_model/policy_preprocessor.json" &&
       -s "$ckpt/pretrained_model/policy_postprocessor.json" &&
       -s "$ckpt/training_state/training_step.json" ]] || return 1
    "$python" - "$base" <<'PY'
import json, sys
from pathlib import Path
base = Path(sys.argv[1])
step = json.loads((base/"005000/training_state/training_step.json").read_text())["step"]
sys.exit(0 if step == 5000 and int((base/"last").resolve().name) >= 5000 else 1)
PY
}
until ready; do
    if ! systemctl --user is-active --quiet so101-v5-fixed-10000.service; then
        sleep 30
        ready || { echo "$(date -Is) Training stopped before checkpoint was ready"; exit 1; }
        break
    fi
    sleep 15
done
echo "$(date -Is) Checkpoint ready"
failed=0
for kind in smolvla act; do
    if [[ "$kind" == smolvla ]]; then model="$ckpt/pretrained_model"; else model="$act"; fi
    if [[ -s "$out/$kind.md" ]]; then continue; fi
    for attempt in 1 2; do
        echo "$(date -Is) Evaluating $kind on CPU (attempt $attempt)"
        if "$python" -u check_v5_offline.py "$kind" "$model" "$out/$kind"; then break; fi
        echo "$(date -Is) $kind failed (attempt $attempt)"
        if [[ "$attempt" == 1 ]]; then sleep 20; else failed=1; fi
    done
done
echo "$(date -Is) Finished, exit code $failed"
exit "$failed"
