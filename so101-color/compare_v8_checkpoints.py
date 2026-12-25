"""Compare completed V7 and V8 runs, with optional same-frame replay. No robot connection."""
import argparse
import gc
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from analyze_v7_pairs import analyze, compare, compare_fixed_targets
from analyze_v7_rollout import MODEL, position_predictor
from pairing_test import PairingTest
from report_v7_pairs import render

RUNS = Path(__file__).resolve().parent/"results_rollout"
BASE = Path.home()/"lerobot_outputs/train/smolvla_red_blue_v8_relative/checkpoints"


def replay(reference, folder, model):
    predict = position_predictor(model)
    predictions = []
    for _, r in reference.iterrows():
        color = "red" if r["指令"] == "红" else "blue"
        tag = f"{r['time']}-{color}-trial{r['轮次']}"
        frames = [cv2.cvtColor(cv2.imread(str(folder/f"{k}-{tag}.jpg")), cv2.COLOR_BGR2RGB)
                  for k in ("color","wrist")]
        state = pd.read_csv(folder/f"color-{tag}.csv",nrows=1).filter(regex=r"\.state$").to_numpy()[0]
        predictions.append(predict(*frames,state,color[0]))
    del predict
    gc.collect()
    return np.asarray(predictions)


def summarize(rows, model):
    if len(rows) != 16 or rows["轮次"].tolist() != list(range(1,17)):
        raise ValueError("需要依次完成 16 轮实机测试。")

    def success(data, field="最终放入"):
        seen = data[data[field] != "?"]
        return f"{(seen[field] == seen['指令']).sum()}/{len(seen)}" if len(seen) else "未评分"

    def pixel_error(a, b):
        return float(np.nanmedian(np.hypot(a, b))) if np.isfinite(a+b).any() else np.nan

    def change_error(pairs, name):
        idx = rows.set_index("轮次")
        def errors(axis):
            diff = idx[name+axis]-idx["实测目标"+axis]
            return diff.loc[pairs["新轮次"]].to_numpy()-diff.loc[pairs["原轮次"]].to_numpy()
        return pixel_error(errors("x"),errors("y"))

    moved, fixed = compare(rows), compare_fixed_targets(rows)
    if len(moved) != 8 or len(fixed) != 8:
        raise ValueError("对照组合不完整，请检查每轮初始位置。")
    result = dict(模型=model, 放入成功=success(rows), 首次夹对=success(rows,"首次夹住"),
                  稳定抬起=success(rows,"稳定抬起"), 搬错次数=int((rows["结果"]=="w").sum()),
                  闭爪可估轮数=int(rows["距实际目标px"].notna().sum()))
    for key, col in (("原配对","类型"),("新配对","类型"),("A","目标点"),("B","目标点"),("红","指令"),("蓝","指令")):
        result[key] = success(rows[rows[col] == key])
    result["新配对B"] = success(rows[(rows.类型=="新配对") & (rows.目标点=="B")])
    for label, name, distance in [("首帧","首帧预测","首帧预测距实际px"), ("闭爪","估计闭爪","距实际目标px")]:
        result[label+"绝对误差px"] = rows[distance].median()
        result[label+"移动目标时位移误差px"] = change_error(moved, name)
        result[label+"移动干扰块时位移误差px"] = change_error(fixed, name)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh",action="store_true",help="重新离线计算 V8 首帧预测")
    parser.add_argument("--same-frames",action="store_true",help="用相同的 V7 20k 首帧重放各模型的辅助分支")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    entries = []
    trials = []
    replay_rows = []
    saved_replays = RUNS/"same_frame_comparison.csv"
    previous = (pd.read_csv(saved_replays).set_index("模型").to_dict("index")
                if args.same_frames and saved_replays.exists() else {})
    for version, step in [(v,s) for v in ("V7","V8") for s in (10000,15000,20000)]:
        name = f"{version} {step:,}"
        folder = RUNS / f"{version.lower()}_{step:06}_pairs"
        scores = folder / "pairing_results.csv"
        if not scores.exists():
            print(f"{name} 还没有实机记录。")
            continue
        path = (MODEL.parents[1] if version=="V7" else BASE)/f"{step:06}"/"pretrained_model"
        test = PairingTest(folder, path)
        if not test.done:
            print(f"{name} 已完成 {test.index}/16，暂不计入。")
            continue
        data = pd.read_csv(scores)
        cached = folder/"pairing_probe.csv"
        prev = pd.read_csv(cached) if cached.is_file() else None
        fresh = prev is not None and prev[data.columns].equals(data)
        if not fresh or (args.refresh and version=="V8"):
            config = json.loads((path/"v7_position.json").read_text())
            if config["step"] != step:
                raise ValueError("位置分支步数与结果文件不一致。")
            analyze(folder, probe=True, model_path=path)
            prev = pd.read_csv(cached)
            prev.to_csv(folder/"pairing_analysis.csv", index=False, encoding="utf-8-sig")
        if not fresh or args.refresh or not (folder/"review.html").is_file():
            render(folder, version, step)
        entries.append(summarize(prev,name))
        trials.append((name,folder,prev))
        if args.same_frames:
            if version=="V7" and not (path/"model.safetensors").exists() and name in previous:
                print(f"{name} 模型已清理，保留之前的同帧重放结果。")
                replay_rows.append({"模型":name, **previous[name]})
                continue
            ref_dir = RUNS/"v7_020000_pairs"
            ref = pd.read_csv(ref_dir/"pairing_probe.csv")
            pred = replay(ref,ref_dir,path)
            ref["首帧预测x"], ref["首帧预测y"] = pred.T
            ref["首帧预测距实际px"] = np.linalg.norm(pred-ref[["实测目标x","实测目标y"]].to_numpy(),axis=1)
            replay_rows.append({"模型":name, **{k:v for k,v in summarize(ref,name).items() if k.startswith("首帧")},
                                "新配对B误差px":ref.loc[(ref.类型=="新配对") & (ref.目标点=="B"),"首帧预测距实际px"].median()})
    if not entries:
        return
    summary = pd.DataFrame(entries).round(2)
    print(summary.T.to_string(header=False))
    if replay_rows:
        same = pd.DataFrame(replay_rows).round(2)
        print(same.to_string(index=False))
        same.to_csv(RUNS/"same_frame_comparison.csv",index=False,encoding="utf-8-sig")
    dest = RUNS/"v8_checkpoint_comparison.csv"
    summary.to_csv(dest,index=False,encoding="utf-8-sig")
    print(dest)
    write_report(summary,trials)


def write_report(summary, trials):
    links = " · ".join(f'<a href="{folder.name}/review.html">{name} 逐轮录像</a>'
                       for name,folder,_ in trials)
    rows = trials[0][2][["轮次","类型","指令","目标点"]].copy()
    for name,_,df in trials:
        rows[name] = df["结果"].map({"y":"成功","n":"失败","w":"搬错","?":"未评分"})
    fail = rows.loc[(rows.iloc[:,4:]=="失败").all(axis=1),"轮次"].tolist()
    line = "所有检查点均失败的轮次为 " + "、".join(map(str,fail)) + "。" if fail else ""
    same_file = RUNS/"same_frame_comparison.csv"
    extra = ""
    if same_file.exists():
        same = pd.read_csv(same_file)
        if same["模型"].tolist()==summary["模型"].tolist():
            extra = ("<h2>固定输入，比较首帧定位</h2><p>使用 V7 20,000 步实机测试的同一套 16 张双相机首帧、指令与关节状态。"
                     "这里只比较位置分支的离线预测，无法推断抓取成功率。</p>"+same.to_html(index=False))
    score = summary.set_index("模型").T
    html = f"""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>SO-101 检查点对照</title><style>
    body{{font:16px/1.6 system-ui;margin:auto;padding:20px;max-width:1000px;color:#173647}}
    table{{border:0;border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
    td,th{{border:1px solid #d9e3ea;padding:5px 10px;text-align:center}}th{{background:#eaf3f6}}
    h1,h2{{font-size:1.3em}}a{{color:#076b7f}}.fail{{background:#fff0e7;color:#a03b07}}
    </style><h1>SO-101 · 双方块指令搬运 · 每个检查点 16 轮</h1><p>{links}</p>
    <p>{line} 每种摆法和指令只执行一次。原配对与新配对均为 8 轮，新配对 B 只有 4 轮。</p>
    {score.to_html()}<p>成功率按已评分次数统计。误差取中位数。闭爪位置由关节读数估算。位移误差衡量从一轮到另一轮，预测或闭爪的位移向量与目标实际位移向量相差多少。</p>
    {extra}<h2>同一计划逐轮对照</h2>{rows.to_html(index=False).replace('<td>失败</td>','<td class="fail">失败</td>')}
    <p>每个版本内的损失权重固定，步数对照用于选检查点。评估相对损失的贡献还需同数据、同采样、同步数的权重对照。</p></html>"""
    (RUNS/"checkpoint_comparison.html").write_text(html,encoding="utf-8")


if __name__=="__main__":
    main()
