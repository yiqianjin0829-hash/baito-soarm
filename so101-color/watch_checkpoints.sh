#!/bin/bash
# Watch a training run: for every new checkpoint run check_language.py, append the result to
# results/language_check.md, commit and push. Runs detached; exits when training has finished.
#   setsid nohup bash watch_checkpoints.sh <train_output_dir> <label_prefix> <train_log> > watch.log 2>&1 &
cd "$(dirname "$0")"
OUT=$1; PREFIX=$2; LOG=$3
source ~/miniforge3/etc/profile.d/conda.sh && conda activate lerobot
done_list=""
while true; do
  for d in $(ls -d "$OUT"/checkpoints/[0-9]* 2>/dev/null | sort); do
    step=$(basename "$d")
    case " $done_list " in *" $step "*) continue;; esac
    [ -f "$d/pretrained_model/model.safetensors" ] || continue
    sleep 120                                   # let the checkpoint finish writing
    k=$((10#$step / 1000))k
    python check_language.py --md results/language_check.md --label "$PREFIX $k" "$d/pretrained_model" 2>&1 | grep -E "red->red|Error|error" | tail -2
    git add results/language_check.md
    git commit -q -m "Language check: $PREFIX $k" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && git push -q || echo "push failed"
    done_list="$done_list $step"
  done
  if grep -q "exit code" "$LOG" 2>/dev/null; then
    n_ck=$(ls -d "$OUT"/checkpoints/[0-9]* 2>/dev/null | wc -l); n_done=$(echo $done_list | wc -w)
    [ "$n_done" -ge "$n_ck" ] && break
  fi
  sleep 60
done
echo "watch finished $(date)"
