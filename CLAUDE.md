# SO-ARM101 / LeRobot 实验仓库

和用户用**中文**沟通。这个仓库是公开的：不要把账号、令牌、密码、公司内部信息写进仓库。
仓库有两个 remote：`origin` 是公开的 `Kin0829/baito-soarm`，`private` 是私人仓库 `Kin0829/baito-private`（SSH，host 别名 `github-kin0829`；gh 登录的是公司账号，不要用它推个人仓库）。日报放 `private/`；`private/`、照片视频、嵌了摄像头画面的 HTML 只能推到 private，`.git/hooks/pre-push` 会拦住推到 origin。公司发的手册和代码包哪个仓库都不放。
私有的交接笔记（课程路线、公司文档要点、日报格式）不在仓库里，在 Windows D 盘：
`D:\soarm_handoff\HANDOFF.md`。在 Ubuntu 上，它位于 D 盘（卷标 `Data`）挂载后的
`soarm_handoff/HANDOFF.md`，一般是 `/media/<用户名>/Data/soarm_handoff/HANDOFF.md`，没挂载的话先在文件管理器里点一下 Data 盘。

## 硬件

- SO-ARM101，主臂（leader）+ 从臂（follower），驱动板都是 CH343（USB `1a86:55d3`）
  - 主臂串口板序列号 `5B79018724`，Windows 上是 COM5
  - 从臂串口板序列号 `5B79017442`，Windows 上是 COM4
  - Linux 上用 `/dev/serial/by-id/` 下含序列号的路径，不要用 ttyACM 编号（会随插入顺序变化）。用户需要在 `dialout` 组里
- 摄像头，都用 MJPG 640x480 @ 30fps：
  - wrist：Innomaker U20CAM-720P，**画面要旋转 180°**（Windows 编号 1）
  - top：Logitech C920 俯视（Windows 编号 2）
  - Linux 上编号会变，用 `/dev/v4l/by-id/` 确认，再截一帧看画面是哪个机位
  - **摄像头位置不能动**：挪过机位后，旧数据训练的模型完全失效（实测）。录数据时的机位就是现在固定的位置
- 校准文件：`so101_follower.json`、`so101_leader.json`（id 分别是 `so101_follower` / `so101_leader`）。
  Windows 上在 `C:\Users\KIN\.cache\huggingface\lerobot\calibration\`，
  Linux 上要复制到 `~/.cache/huggingface/lerobot/calibration/`，保持同样的子目录结构，这样就不用重新校准
- 从臂位置环 P 系数：**录数据和实机推理都用 P=24**（`--robot.position_p_coefficient=24`），D 保持默认。
  P=32 延迟更低，但在 ACT 实测时抖动大；提高 D 从来没有帮助

## 现有数据和模型（在 Windows 分区上，Ubuntu 可以直接复制）

| 内容 | Windows 路径 |
|---|---|
| 数据集 v2（40 条，14259 帧，干净） | `C:\Users\KIN\.cache\huggingface\lerobot\local\block_into_tape_v2_20261203_154326` |
| ACT 模型 v2（30k 步，推荐用 `checkpoints/last`） | `C:\Users\KIN\lerobot_outputs\train\act_block_into_tape_v2` |
| 训练启动脚本和日志 | `C:\Users\KIN\lerobot_outputs\` |

- 任务：`Put the blue block into the tape roll`（胶带卷固定在桌上当终点）
- 数据集是 LeRobot v3 格式，用 LeRobot 0.7.0 录制。repo_id 是 `local/block_into_tape_v2_20261203_154326`
- 训练命令要点：`--policy.type=act --batch_size=8 --steps=30000 --dataset.image_transforms.enable=true`。
  Windows 上 `--dataset.image_transforms.backend=gpu --dataset.image_transforms.gpu_compile=false`（没有 triton），
  比 CPU 做增强快约 2 倍。RTX 4060 Laptop 上约 2.9 step/s，30k 步约 3 小时

## 实验结论（2026-12-03，v2 模型，P=24）

- 用 `rollout_jitter.py` 测：不开平滑时，每 100 步（3.3 秒）推理一次，每次约 0.2 秒，会有停顿和指令跳变
- 开 Temporal Ensembling（`--temporal-ensemble 0.01`）后，每步推理约 16 ms，30 Hz 跑得动。
  指令粗糙度 1.04→0.06，从臂反向抖动 19.3→2.7 次/轮，**抖动基本消除**。成功率约 9/10
- 换成其他颜色的方块不影响成功率；**同时放多个方块会失败**（ACT 不接收语言指令，训练时画面里只有一个方块）。
  下一步的思路：录数据时加入其他颜色的干扰方块，或者改用 SmolVLA

## 仓库里的脚本（`so101-latency/`）

- `measure_latency.py` / `analyze_latency.py`：测主从跟随延迟（详见 README.md）
- `rollout_jitter.py`：跑 ACT 模型做多轮实机测试，并记录、分析抖动。
  Linux 示例：
  `python rollout_jitter.py --policy-path <模型>/checkpoints/last/pretrained_model --follower-port /dev/serial/by-id/<从臂> --wrist-cam /dev/v4l/by-id/<wrist>-video-index0 --top-cam /dev/v4l/by-id/<C920>-video-index0 --temporal-ensemble 0.01`。
  分析已保存的记录：`--analyze results_rollout/<文件>.csv`
- `camera_preview.py`：两路摄像头的实时预览（目前写死了 Windows DirectShow）
- `results/`：延迟测量结果；`results_rollout/`：ACT 实机测试的原始记录

## 踩过的坑

- 摄像头被一个没退干净的进程占住后，C920 必须重新插拔才能恢复。脚本退出时要彻底退出（已经用 `os._exit` 处理）
- `lerobot-record` 会在 repo_id 后面自动加时间戳；续录（`--resume=true`）时要写完整的 repo_id，同时加上 `--dataset.root`
- 录数据时按方向键 → 只按一次；连按两次会生成空的 episode，然后报错 "You must add one or several frames"
- pynput 是全局监听键盘：录数据时不要在其他窗口打字（按到 q 或 Esc 会中断录制）
- 删除 episode：`lerobot-edit-dataset --operation.type=delete_episodes`。用户希望数据集保持干净，直接在原数据上删，不留备份
- 长时间训练要在后台独立运行（Windows 上是用 Start-Process 启动 .ps1），不要绑在 Claude 的后台任务上（大约 10 分钟会被停掉）

## 这台电脑

Lenovo Legion Y7000P（i7-13620H、RTX 4060 Laptop 8GB、16GB 内存、1TB NVMe）。
Windows 11 和 Ubuntu 22.04.5 双系统，Ubuntu 分到约 117GB。
Windows 上的环境：`C:\Users\KIN\miniforge3\envs\lerobot`（Python 3.12，LeRobot 0.7.0）。WSL 里还有一个旧环境，**不要删**。
Isaac Sim 5.1 / Isaac Lab 2.3 的官方最低要求是 16GB 显存、32GB 内存，这台电脑达不到：
跑 Isaac Sim 前先加 swap，场景尽量简单；跑不动就记录现象，再找上司商量。
