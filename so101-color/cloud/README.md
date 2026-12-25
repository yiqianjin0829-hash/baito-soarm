# 在 Hugging Face Jobs 运行 SO-101 V7

在 Ubuntu 仓库根目录执行以下命令。脚本使用已有的 lerobot 环境。每一步都独立运行，上传结束后不会自动计费训练。

## 1. 登录与本机预览

```bash
bash so101-color/hf_v7.sh whoami
bash so101-color/hf_v7.sh plan
bash so101-color/hf_v7.sh prices
```

沿用本机当前账号，输出不符时先停下核对。浏览器里确认公司授权的账号。令牌和设备验证码只在本机使用。确认当前账号有在计费空间内创建私有存储桶、读写存储和管理 Jobs 的权限，并核对剩余余额。若公司指定了资源组或存储区域，先按公司要求调整配置再提交。

## 2. 上传到公司私有存储桶

把下方引号内的内容替换成实际的计费账号或组织 ID。重开终端后需要重新设置 ORG。

```bash
ORG='计费账号或组织ID'
bash so101-color/hf_v7.sh upload "$ORG"
```

先确认公司允许上传示教数据和代码。约 333 MiB，包括两个机位的完整源 MP4，内含未被训练索引选中的旧示教和裁剪区间外的画面。输入 UPLOAD 后才会在该空间创建或复用私有桶并上传。私有桶仍受组织内部权限控制。保留输出的桶名。文件内容变动会生成新的桶名。

## 3. 一次提交试跑与正式训练

```bash
bash so101-color/hf_v7.sh train "$ORG"
```

核对账号和预算后输入 TRAIN 会启动一次付费任务。A100-large 使用 batch size 8，先试跑 2 步，成功后自动从 SmolVLA 基座开始正式训练，目标 20,000 步。启动器校验输入清单后，只在任务临时副本中设置步数、保存间隔和 batch，不需要改写已上传的数据。安装、下载、试跑、训练和保存共用 84 分钟时限，不自动重试。按每小时 2.50 美元计算，84 分钟算力费约 3.50 美元。提交前校验当前费率，预计 GPU 费超过 3.51 美元时退出。存储费、其他任务、计费取整等需要另行核对。

超时会停止，即使尚未达到目标步数。记录 Job URL 和输出目录。确认任务在 HF 页面运行后可切换到 Windows，通过浏览器查看进度。关闭终端不会取消任务，需要停止时在 Job 页面取消。脚本检查当前计费空间中带 V7 15k 或 20k 实验标签的历史任务，防止重复提交。

## 4. 找回模型

私有桶中每 5,000 步生成一个 `runs/train-…/检查点编号/` 目录，包含模型和训练状态。只选有 `COMPLETE` 文件的目录。四个目标编号为 `005000`、`010000`、`015000`、`020000`，提前停止时用最后一个完整编号。可在 Ubuntu 终端执行以下命令下载最后一个模型，替换两个变量为实际输出的完整名称。

```bash
BUCKET='计费空间ID/so101-v7-版本号'
RUN='train-实际运行编号'
~/miniforge3/envs/lerobot/bin/hf buckets sync "hf://buckets/$BUCKET/runs/$RUN/020000/pretrained_model" "$HOME/lerobot_outputs/$RUN/pretrained_model"
```

正式任务不自动恢复中断进度。重新提交前应先核对实际支出。实际云端环境需要通过试跑验证。

[HF Jobs 训练说明](https://huggingface.co/docs/hub/jobs-training) · [配置](https://huggingface.co/docs/hub/jobs-configuration) · [费用](https://huggingface.co/docs/hub/jobs-pricing)
