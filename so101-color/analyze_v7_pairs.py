"""Read scored pairing runs offline and compare first closure with the old partner."""
from pathlib import Path
import argparse
import cv2
import numpy as np
import pandas as pd

from analyze_v7_rollout import fit, features, xy
from pairing_test import read_pairs, STAGES


def point(row, name):
    return int(row[name+"点x"]), int(row[name+"点y"])


def compare(result):
    """Match original vs recombined layouts by the stationary distractor and instruction."""
    baseline = {}
    for _, row in result[result["类型"] == "原配对"].iterrows():
        other = "B" if row["目标点"] == "A" else "A"
        baseline[(point(row, other), row["指令"])] = row
    matched = []
    for _, row in result[result["类型"] == "新配对"].iterrows():
        other = "B" if row["目标点"] == "A" else "A"
        orig = baseline.get((point(row, other), row["指令"]))
        if orig is None:
            continue
        def shift(name):
            return np.array([row[name+axis]-orig[name+axis] for axis in "xy"])
        target, grip = shift("实测目标"), shift("估计闭爪")
        if target @ target < 1:
            continue
        matched.append(dict(原轮次=orig["轮次"], 新轮次=row["轮次"], 指令=row["指令"], 目标点=row["目标点"],
                            原结果=orig["结果"], 新结果=row["结果"], 目标移动px=np.linalg.norm(target),
                            闭爪沿目标方向移动px=grip @ target / np.linalg.norm(target),
                            跟随比例=(grip @ target)/(target @ target),
                            原偏差px=orig["距实际目标px"], 新偏差px=row["距实际目标px"]))
    return pd.DataFrame(matched)


def compare_fixed_targets(result):
    """Compare aiming errors when only the distractor's planned location changes."""
    def key(row):
        return point(row, row["目标点"]), row["指令"]
    baseline = {key(r): r for _, r in result[result["类型"] == "原配对"].iterrows()}
    matched = []
    for _, row in result[result["类型"] == "新配对"].iterrows():
        orig = baseline.get(key(row))
        if orig is None:
            continue
        def shift(name):
            return np.array([row[name+axis]-orig[name+axis] for axis in "xy"])
        delta = shift("实测目标")
        residual = shift("估计闭爪") - delta
        matched.append(dict(原轮次=orig["轮次"], 新轮次=row["轮次"], 指令=row["指令"], 目标点=row["目标点"],
                            原结果=orig["结果"], 新结果=row["结果"], 目标复位误差px=np.linalg.norm(delta),
                            闭爪偏差变化x=residual[0], 闭爪偏差变化y=residual[1],
                            闭爪偏差向量变化量px=np.linalg.norm(residual),
                            原偏差px=orig["距实际目标px"], 新偏差px=row["距实际目标px"]))
    return pd.DataFrame(matched)


def analyze(folder, probe=False, model_path=None):
    scores = folder/"pairing_results.csv"
    if not scores.is_file():
        print("还没有已评分的轮次。")
        return
    rows = pd.read_csv(scores)
    ref = {}
    for row in read_pairs():
        if row["类型"] == "原配对":
            for a, b in ("AB", "BA"):
                ref[point(row, a)] = point(row, b)
    regression = fit()
    if probe:
        from analyze_v7_rollout import MODEL, position_predictor
        model_path = model_path or MODEL
        if not all(Path(path).resolve() == model_path.resolve() for path in rows["policy"]):
            raise ValueError("结果记录与指定的模型不一致")
        predict = position_predictor(model_path)
    details = []
    for _, row in rows.iterrows():
        color = "red" if row["指令"] == "红" else "blue"
        tag = f"{row['time']}-{color}-trial{row['轮次']}"
        top = cv2.imread(str(folder/f"color-{tag}.jpg"))
        if top is None:
            raise ValueError(f"Missing first frame: {tag}")
        target = xy(top[:,:,::-1], color[0])
        other = "B" if row["目标点"] == "A" else "A"
        learned = np.array(ref[point(row, other)])
        q = pd.read_csv(folder/f"color-{tag}.csv").filter(regex=r"\.state$").to_numpy()
        closures = np.flatnonzero((q[:-1,5] >= 14) & (q[1:,5] < 14)) + 1
        est = np.full(2,np.nan)
        lift = np.nan
        if len(closures):
            k = closures[0]
            est = (features(q[[k]]) @ regression)[0]
            if k+30 <= len(q):
                lift = np.median(q[k+20:k+30,5])
        details.append(dict(实测目标x=target[0],实测目标y=target[1],估计闭爪x=est[0],估计闭爪y=est[1],
                            对应旧点x=learned[0],对应旧点y=learned[1],
                            距实际目标px=np.linalg.norm(est-target),距旧配对目标px=np.linalg.norm(est-learned),
                            抬起阶段开度=lift))
        if probe:
            wrist = cv2.imread(str(folder/f"wrist-{tag}.jpg"))
            pred = predict(cv2.cvtColor(top, cv2.COLOR_BGR2RGB), cv2.cvtColor(wrist, cv2.COLOR_BGR2RGB),
                           q[0], color[0])
            details[-1].update(首帧预测x=pred[0],首帧预测y=pred[1],首帧预测距实际px=np.linalg.norm(pred-target),
                               首帧预测距旧配对px=np.linalg.norm(pred-learned))
    result = pd.concat([rows,pd.DataFrame(details)],axis=1)
    result.to_csv(folder/("pairing_probe.csv" if probe else "pairing_analysis.csv"),
                  index=False,encoding="utf-8-sig",float_format="%.2f")
    changes = compare(result)
    fixed = compare_fixed_targets(result)
    if not fixed.empty:
        fixed.to_csv(folder/"pairing_fixed_targets.csv",index=False,encoding="utf-8-sig",float_format="%.3f")
    if not changes.empty:
        changes.to_csv(folder/"pairing_changes.csv",index=False,encoding="utf-8-sig",float_format="%.3f")
        print(changes.round(2).to_string(index=False))
    print(result[["轮次","类型","指令","目标点","结果","距实际目标px","距旧配对目标px","抬起阶段开度"]].round(1).to_string(index=False))
    for name, group in result.groupby("类型",sort=False):
        print(name,len(group),"轮")
        for key in STAGES:
            scored=group[group[key]!="?"]
            if len(scored):
                print(f"  {key}正确 {sum(scored[key]==scored['指令'])}/{len(scored)}，未知 {len(group)-len(scored)}")
        print("  闭爪偏差中位数",round(group["距实际目标px"].median(),1))
        if name=="新配对":
            valid=group.dropna(subset=["距实际目标px"])
            print("  闭爪更接近原搭档点",sum(valid["距旧配对目标px"]<valid["距实际目标px"]),"/",len(valid))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=Path(__file__).resolve().parent/"results_rollout/v7_020000_pairs")
    parser.add_argument("--probe", action="store_true", help="离线重放首帧，读取 V7 位置分支")
    args=parser.parse_args()
    analyze(args.folder, args.probe)
