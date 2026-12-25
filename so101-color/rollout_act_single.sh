#!/bin/bash
# Single-block control for the two-camera ACT V2 runs. Keep the same motion settings.
set -eo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
echo "ACT 单块测试 · 只放一个方块 · r/b 标记实物颜色并启动 · 模型直接读取两路原图"
exec bash "$here/rollout_act_fade.sh" --output "$here/results_rollout/act_v2_single" "$@" --fade 0
