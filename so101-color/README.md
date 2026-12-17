# so101-color：语音指定颜色，把红/蓝方块放进胶带卷（SmolVLA）

桌上同时放一个红方块和一个蓝方块（位置随机），用英语说出要哪个颜色，机械臂把那个方块放进胶带卷。
环境：Ubuntu 22.04、LeRobot 0.7.0（conda 环境 `lerobot`）、RTX 4060 Laptop 8GB。

## 脚本

| 文件 | 用途 |
|---|---|
| `record.sh` / `record_color.py` | 成对录数据：同一摆放先后录红、蓝各一条（每组第一个颜色轮换），有中文提示和语音播报，reset 阶段等按 → 才结束 |
| `rollout_color.py` | 实机测试。异步推理 + 每个动作块做居中滑动平均（`--smooth`）+ 新旧块交叉淡入（`--blend`），`--replan` 控制多早开始推下一块。`--voice` 用语音选颜色。每轮保存 CSV 和开始时的俯视画面（jpg 只留在本地） |
| `voice_command.py` | 按回车说话 → faster-whisper（CPU，`small.en`）→ 从句子判断颜色，支持否定（"not the red one" → blue）。`--selftest` 跑解析测试 |
| `check_language.py` | 离线检查模型是否真的按指令选颜色（见 `results/language_check.md`） |
| `watch_checkpoints.sh` | 训练时每出一个存档就跑 `check_language.py`，结果追加到 `results/language_check.md` 并推送到 GitHub |
| `rollout_rtc.sh` | 用官方 `lerobot-rollout --inference.type=rtc` 跑（试过，抖动仍大，见下） |

## 数据

`local/red_blue_into_tape_20261216_201938`：80 条（40 组），23932 帧，30fps。
指令只有两句：`Put the red block into the tape roll` / `Put the blue block into the tape roll`。
方块起始位置集中在胶带卷右上方约 1/4 桌面。

## 进展（2026-12-16 ~ 12-17）

1. **v1**（SmolVLA，只训练 action expert，batch 8，20k 步，无增强）
   - 不做处理直接执行：很抖。原因是每个动作块内部就是锯齿状（粗糙度约为示教的 8 倍），块与块交接处平均跳 3.5°
   - RTC（官方）只解决交接，块内锯齿还在，仍然抖
   - `rollout_color.py` 的平滑（滑动平均 7 + 交叉淡入 15）：模拟中粗糙度 1.66 → 0.17（示教 0.15），实机不抖了
   - 实机 8 次：成功 1，抓错颜色 1，失败 6（大多夹空）
2. **v2**（batch 16，30k 步，只开颜色类增强：亮度/对比度/饱和度/色调/锐度，不做平移旋转）
   - 离线在训练画面上误差 2.1° → 0.94°，拟合明显更好；但实机：自由摆放 15 次成功 2；范围内 9 次成功 1；`--replan 44 --blend 5` 12 次成功 1，**说蓝时 8 次里 7 次去抓了红**
   - **根本原因（离线测试）：模型基本没学会按指令选颜色。** 第 0 帧只靠指令时，红/蓝两条指令预测的动作只差 4.9°（真实轨迹差 8.6°），
     即往两个方块中间走，夹空后随便抓一个。1 万→3 万步没有改善，再训练无用
3. **v3**（进行中）：解冻 VLM 的语言部分（`--policy.train_expert_only=false`，视觉编码器仍冻结），可训练参数 1 亿 → 3.1 亿，
   batch 8，30k 步，显存 5.4GB，约 4.6 小时。每个存档的语言测试结果见 `results/language_check.md`

## 实机测试汇总（`results_rollout/color_trials.csv`）

| 模型 / 设置 | 次数 | 成功 | 抓错颜色 | 其他失败 |
|---|---|---|---|---|
| v1，smooth 7 / blend 15 / replan 25 | 8 | 1 | 1 | 6 |
| v2，同上，自由摆放 | 15 | 2 | 2 | 11 |
| v2，同上，录制范围内 | 9 | 1 | 0 记录（实际多次抓错，当时记成 n） | 8 |
| v2，smooth 7 / blend 5 / replan 44 | 12 | 1 | 8 | 3 |
