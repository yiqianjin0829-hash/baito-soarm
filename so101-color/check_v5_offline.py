"""Replay recorded observations locally, using CPU by default. No devices are opened."""
import argparse
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import av
import cv2
import numpy as np
import pandas as pd
import torch
from lerobot.policies.factory import make_pre_post_processors

HERE = Path(__file__).resolve().parent
ROOT = Path.home() / ".cache/huggingface/lerobot/local"
SETS = {"固定": "red_blue_v5_fixed_trim", "随机": "red_blue_into_tape_20261216_201938"}
TASKS = ["Put the red block into the tape roll", "Put the blue block into the tape roll"]
cv2.setNumThreads(1)


def frame(root, episode, cam, offset):
    key = f"videos/observation.images.{cam}/"
    chunk, file = (int(episode[key + field]) for field in ("chunk_index", "file_index"))
    path = root / key / f"chunk-{chunk:03d}/file-{file:03d}.mp4"
    index = round(episode[key + "from_timestamp"] * 30) + offset
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        stream.thread_count = 1
        video.seek(int(index / 30 / stream.time_base), stream=stream, backward=True)
        for f in video.decode(stream):
            if round(f.time * 30) == index:
                return f.to_ndarray(format="rgb24")
    raise ValueError(f"Missing frame {index} in {path}")


def rgb(image):
    return torch.from_numpy(image).permute(2, 0, 1).float() / 255


def hide_other(image, cam, target, fixed):
    """Apply the original ACT diagnostic mask, with tighter table bounds for V5."""
    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2HSV))
    red = ((h < 10) | (h > 170)) & (s > 112) & (v > 45)
    blue = (h > 98) & (h < 140) & (s > 92) & (v > 28)
    mask = blue if target == 0 else red
    if cam == "top":
        y, x = (180, 235) if fixed else (110, 110)
        mask[:y, :] = mask[430:, :] = mask[:, :x] = mask[:, 430:] = False
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    tensor = rgb(image)
    if count < 2:
        return tensor
    i = 1 + np.argmax(stats[1:, 4])
    if stats[i, 4] < (250 if cam == "top" else 800):
        return tensor
    kernel = np.ones((13, 13) if cam == "top" else (25, 25), "uint8")
    region = cv2.dilate((labels == i).astype("uint8"), kernel).astype(bool)
    border = cv2.dilate(region.astype("uint8"), kernel).astype(bool) & ~region
    if not border.any():
        return tensor
    background = tensor[:, border].median(1).values[:, None, None]
    return torch.where(torch.from_numpy(region)[None], background, tensor)


def load_policy(kind, path, device="cpu"):
    if kind == "act":
        from lerobot.policies.act.configuration_act import ACTConfig
        from lerobot.policies.act.modeling_act import ACTPolicy as Policy
        cfg = ACTConfig.from_pretrained(path)
        cfg.pretrained_backbone_weights = None
    else:
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy as Policy
        cfg = SmolVLAConfig.from_pretrained(path)
    cfg.device = device
    model = Policy.from_pretrained(path, config=cfg).to(device).float().eval()
    pre, post = make_pre_post_processors(
        cfg, pretrained_path=path, preprocessor_overrides={"device_processor": {"device": device}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}})

    @torch.inference_mode()
    def predict(top, wrist, state, color):
        model.reset()
        torch.manual_seed(0)
        batch = {"observation.state": torch.as_tensor(state).float()[None],
                 "observation.images.top": top[None], "observation.images.wrist": wrist[None]}
        if kind != "act":
            batch["task"] = [TASKS[color]]
        inputs = pre(batch)
        kwargs = {}
        if kind == "smolvla" and device == "cuda":
            # Match the CPU RNG used by the 5k report, even when replaying on CUDA.
            kwargs["noise"] = model.model.sample_noise((1, cfg.chunk_size, cfg.max_action_dim), "cpu")
        seq = post(model.predict_action_chunk(inputs, **kwargs))[0].cpu().numpy()
        if seq.shape != (100 if kind == "act" else 50, 6) or not np.isfinite(seq).all():
            raise ValueError(f"Unexpected prediction {seq.shape} or non-finite output")
        return seq

    return predict


def first_close(group):
    grip = np.stack(group.action)[:190, 5]
    crossings = np.flatnonzero((grip[1:] < 12) & (grip[:-1] >= 12))
    if not len(crossings):
        raise ValueError("No first gripper closure")
    return int(crossings[0]) + 1


def evaluate(args, predict, name, audit):
    root = ROOT / SETS[name]
    eps = pd.read_parquet(root / "meta/episodes").set_index("episode_index").sort_index()
    data = pd.read_parquet(root / "data").sort_values("index")
    groups = dict(tuple(data.groupby("episode_index")))
    fixed = name == "固定"
    if len(eps) != (48 if fixed else 80):
        raise ValueError("Unexpected dataset size")
    rows, close_rows = [], []
    for i in range(0, min(len(eps), 2 * args.pairs), 2):
        pair = sorted([i, i + 1], key=lambda j: TASKS.index(eps.loc[j, "tasks"][0]))
        if [eps.loc[j, "tasks"][0] for j in pair] != TASKS:
            raise ValueError(f"Not a red/blue pair at episode {i}")
        if fixed and audit.loc[i, "目标点"] == audit.loc[i + 1, "目标点"]:
            raise ValueError("V5 pair needs opposite targets")
        reference = []
        for color, j in enumerate(pair):
            g = groups[j]
            if fixed:
                k = int(audit.loc[j, "抓取帧"] - audit.loc[j, "起帧"])
                if len(g) != audit.loc[j, "有效帧数"] or audit.loc[j, "指令"] != "红蓝"[color]:
                    raise ValueError(f"V5 audit mismatch for {j}")
            else:
                k = first_close(g)
            reference.append(float(g["observation.state"].iloc[k][0]))
            if fixed:
                # Condition on a real, on-trajectory observation 12 frames before grasp.
                cams = []
                for cam in ("top", "wrist"):
                    image = frame(root, eps.loc[j], cam, k - 12)
                    cams.append(hide_other(image, cam, color, fixed) if args.kind == "act" else rgb(image))
                seq = predict(*cams, g["observation.state"].iloc[k - 12], color)
                err = abs(seq[12] - g.action.iloc[k])
                close_rows.append({"条次": j + 1, "指令": "红蓝"[color], "目标点": audit.loc[j, "目标点"],
                                   "底座误差度": err[0], "肘误差度": err[2], "前五轴平均误差度": err[:5].mean(),
                                   "夹爪开度误差": err[5]})
        # Use just ONE observation for both tests. The second episode is a reference only.
        top, wrist = [frame(root, eps.loc[i], cam, 0) for cam in ("top", "wrist")]
        state = groups[i]["observation.state"].iloc[0]
        views = {"原图": [(rgb(top), rgb(wrist))] * 2}
        if args.kind == "act":
            views["双路遮挡"] = [(hide_other(top, "top", c, fixed),
                                 hide_other(wrist, "wrist", c, fixed)) for c in (0, 1)]
        for mode, inputs in views.items():
            tail = 10 if args.kind == "act" else 5
            pan = [float(predict(*inputs[c], state, c)[-tail:, 0].mean()) for c in (0, 1)]
            gap = reference[0] - reference[1]
            delta = pan[0] - pan[1]
            row = {"数据": name, "组": i // 2 + 1, "处理": mode, "首帧episode": i,
                   "红示教": reference[0], "蓝示教": reference[1], "红预测": pan[0], "蓝预测": pan[1],
                   "示教角差超过10度": abs(gap) > 10, "转向正确": delta * gap > 0,
                   "幅度比": delta / gap if gap else np.nan}
            for c, color in enumerate("红蓝"):
                row[color + "更近"] = abs(pan[c] - reference[c]) < abs(pan[c] - reference[1-c])
            rows.append(row)
        print(args.kind, name, i // 2 + 1, flush=True)
    return rows, close_rows


def save(args, rows, closes):
    prefix = args.output
    prefix.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(prefix.with_suffix(".csv"), index=False, encoding="utf-8-sig", float_format="%.4f")
    lines = [f"# {args.kind} 离线回放", "", f"模型 `{args.model}`", "",
             "每组固定同一首帧、双摄像头和关节状态。固定组来自 V5 训练示教。"
             "每组的红蓝示教来自两次摆放，可能存在少量偏移。",
             "红、蓝两列分别统计预测底座角更靠近指定颜色示教抓取角的次数。仅衡量靠近方向。",
             "转向统计只纳入示教抓取时底座角相差超过 10° 的组。幅度比为预测红蓝角差除以示教抓取角差，"
             "接近 1 表示两次预测分得足够开，仍可能同时偏向一侧。"]
    if args.kind == "act":
        lines += ["ACT 对照原图与双摄像头隐藏干扰色。用第 91–100 步底座均值判定更接近哪个示教角度。"
                  "原图下 ACT 无目标输入，两次预测相同。抓取前的预测使用双路遮挡。"]
    else:
        lines += [f"SmolVLA 使用 {args.device.upper()} FP32 推理，保持同一随机种子，只换英文指令，用第 46–50 步底座均值比较。此时通常还没抓取。"]
    lines += ["", "| 数据 | 处理 | 总组数 | 转向正确 / 可区分组 | 幅度比中位数 | 红 | 蓝 | 两色均正确 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for (name, mode), part in table.groupby(["数据", "处理"], sort=False):
        sub = part[part["示教角差超过10度"]]
        red, blue = sub["红更近"], sub["蓝更近"]
        nearer = " | ".join(f"{ok.sum()}/{len(sub)}" for ok in (red, blue, red & blue))
        lines.append(f"| {name} | {mode} | {len(part)} | {sub['转向正确'].sum()}/{len(sub)} | "
                     f"{sub['幅度比'].median():.2f} | {nearer} |")
    if closes:
        close = pd.DataFrame(closes)
        close.to_csv(str(prefix) + "_grasp.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
        lines += ["", f"另对 {len(close)} 条 V5 示教，从抓取前 12 帧（0.4 秒）的真实观测开始预测，"
                  "取第 13 个动作与示教抓取帧的指令比较。以下为平均绝对误差。", "",
                  "| 指令 | 底座 ° | 肘 ° | 前五轴平均 ° | 夹爪开度（0–100） |", "|---|---:|---:|---:|---:|"]
        for color, group in close.groupby("指令"):
            lines.append(f"| {color} | " + " | ".join(f"{x:.2f}" for x in group.iloc[:, 3:].mean()) + " |")
    lines += ["", "本测试没有让预测动作改变下一帧，也没有验证夹持、碰撞和放置。所有数字均不能当成实机成功率。"]
    report = prefix.with_suffix(".md")
    temp = report.with_suffix(".md.tmp")
    temp.write_text("\n".join(lines) + "\n")
    temp.replace(report)
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["act", "smolvla"])
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--pairs", type=int, default=40, help="maximum number of pairs per dataset")
    parser.add_argument("--include-random", action="store_true", help="also check older random layouts")
    args = parser.parse_args()
    datasets = list(SETS) if args.include_random else ["固定"]
    print("回放数据集", [SETS[name] for name in datasets], flush=True)
    predict = load_policy(args.kind, str(args.model), args.device)
    audit = pd.read_csv(HERE / "results/v5_fixed_audit.csv")
    all_rows, all_closes = [], []
    for name in datasets:
        rows, closes = evaluate(args, predict, name, audit)
        all_rows.extend(rows)
        all_closes.extend(closes)
    save(args, all_rows, all_closes)
