# Unitree G1 速度跟踪（Isaac Lab 训练 → MuJoCo sim2sim）

在这台电脑（RTX 4060 Laptop 8GB、16GB 内存）上跑通的配置。这里只放自己写的脚本和补丁；
公司发的手册、`humanoid-isaac-ros2` 压缩包和里面的代码不放进仓库。

## 环境

- Isaac Sim 5.1 / Isaac Lab 2.3：conda 环境 `leisaac`（torch 2.7.0+cu128）
- rsl_rl 3.0.1、tensordict 0.8.3 装在 `~/work/rl_pydeps`（不装进 leisaac，避免 torch 被升级）
- 训练代码：`~/work/humanoid-isaac-ros2/unitree/unitree_rl_lab`

## 文件

| 文件 | 用途 |
|---|---|
| `run_g1.sh` | 启动脚本，放到 `~/work/run_g1.sh` 使用（见文件开头的示例） |
| `patches/unitree_rl_lab-train-isaaclab23.patch` | Isaac Lab 2.3 删掉了 `dump_pickle`，不改的话 train.py 一启动就退出 |
| `patches/unitree_rl_lab-deploy-keyboard.patch` | `g1_ctrl` 用键盘代替手柄（没有有线手柄） |
| `patches/unitree_mujoco-config.patch` | unitree_mujoco 的设置：G1 29 自由度、`lo` 网卡、不用手柄 |

打补丁（在对应代码的根目录执行）：

```bash
cd ~/work/humanoid-isaac-ros2/unitree/unitree_rl_lab
patch -p1 < ~/baito/rl/g1/patches/unitree_rl_lab-train-isaaclab23.patch
patch -p1 < ~/baito/rl/g1/patches/unitree_rl_lab-deploy-keyboard.patch
cd ~/work/unitree_mujoco && patch -p1 < ~/baito/rl/g1/patches/unitree_mujoco-config.patch
```

## 训练

```bash
cd ~/work && nohup bash ~/work/run_g1.sh train.py --headless --task Unitree-G1-29dof-Velocity \
  --num_envs 4096 --max_iterations 1000 > ~/work/train_g1.log 2>&1 &
```

- 4096 个环境：显存约 6GB，每次迭代约 3.2 秒（性能模式）
- 2026-12-23 的 run `2026-12-23_21-16-07`：1000 次迭代，52 分 55 秒，最终平均奖励 7.03。
  速度指令课程一次都没扩大（上限仍是 0.1 m/s），回放时给大的速度指令会摔倒
- 继续训练：加 `--resume --load_run 2026-12-23_21-16-07 --checkpoint model_999.pt`
- 日志和模型在 `unitree_rl_lab/logs/rsl_rl/unitree_g1_29dof_velocity/`（不进仓库）

## MuJoCo sim2sim

依赖：`unitree_sdk2`（装到 /usr/local，装完要 `sudo ldconfig`）、`unitree_mujoco`、MuJoCo 3.3.6。

```bash
# 终端 1：仿真器
cd ~/work/unitree_mujoco/simulate/build && ./unitree_mujoco
# 终端 2：部署程序（键盘输入要在这个终端里）
cd ~/work/humanoid-isaac-ros2/unitree/unitree_rl_lab/deploy/robots/g1_29dof/build && ./g1_ctrl --network lo
```

- `g1_ctrl` 终端：`1` 站立，`2` 启动策略，`0` 停止（Passive）；
  `w/s` 前后、`a/d` 左右、`q/e` 转向，每按一次 ±0.1，空格归零
- MuJoCo 窗口：`9` 开关吊绳，`8`/`↓` 放长，`7`/`↑` 收短，Backspace 重置
- 默认用官方模型（`config/policy/velocity`）。换成自己的模型：把 `config/config.yaml` 的
  `policy_dir` 改成 logs 下的 run，并把那个 run 的 `params/deploy.yaml` 里的
  `velocity_commands:` 改成 `keyboard_velocity_commands:`
