"""Local-only comparison of V7 failures with measured V8 demonstration positions."""
from pathlib import Path
import json
import cv2
import numpy as np
import pandas as pd
from analyze_v7_rollout import position_predictor, xy, OUT, fit, features, close
from audit_v8 import first_images, V8, OUTPUT

DEST = OUTPUT.parent
PAIR = DEST.parents[1] / "results_rollout/v7_020000_pairs"
COLORS = {"红": "r", "蓝": "b"}


def examples():
    d = pd.read_csv(OUTPUT)
    samples = []
    for _, r in d.iterrows():
        row = dict(episode=r["序号"], target=COLORS[r["指令"]], site=r["目标点"], layout=r["布局"])
        for p in "AB":
            for k in "xy":
                row[COLORS[r[p+"点颜色"]] + k] = r[p+"点"+k]
        samples.append(row)
    return pd.DataFrame(samples)


def pairing():
    trials = []
    for _, r in pd.read_csv(PAIR / "pairing_probe.csv").iterrows():
        c = COLORS[r["指令"]]
        color = {"r": "red", "b": "blue"}[c]
        photo = PAIR / f"color-{r['time']}-{color}-trial{r['轮次']}.jpg"
        pic = cv2.cvtColor(cv2.imread(str(photo)), cv2.COLOR_BGR2RGB)
        trials.append(dict(trial=r["轮次"],target=c,result=r["结果"],rx=xy(pic,"r")[0],ry=xy(pic,"r")[1],
                           bx=xy(pic,"b")[0],by=xy(pic,"b")[1]))
    return pd.DataFrame(trials)


def coverage(old, new):
    rows = []
    for label, tests in [("配对", pairing()), ("自由", pd.read_csv(OUT/"trials.csv"))]:
        for _, t in tests.iterrows():
            goal = t.target
            other = "b" if goal == "r" else "r"
            row = dict(测试=label,轮次=t.trial,指令="红" if goal=="r" else "蓝",结果=t.result,
                       目标x=t[goal+"x"],目标y=t[goal+"y"])
            for name, pool in [("原64", old), ("新增24", new)]:
                candidates = pool[pool.target == goal]
                def dist(c):
                    return np.hypot(candidates[c+"x"]-t[c+"x"],candidates[c+"y"]-t[c+"y"])
                dg, do = dist(goal), dist(other)
                both = np.maximum(dg, do)
                idx = both.idxmin()
                row.update({name+"最近组合距离":both.loc[idx], name+"示教序号":int(candidates.loc[idx,"episode"])+(name=="原64"),
                            name+"该条目标距离":dg.loc[idx], name+"该条干扰块距离":do.loc[idx],
                            name+"单看目标最近距离":dg.min()})
            row["合并后最近组合距离"] = min(row["原64最近组合距离"],row["新增24最近组合距离"])
            rows.append(row)
    return pd.DataFrame(rows)


def replay(new):
    eps = pd.read_parquet(V8/"meta/episodes").set_index("episode_index").loc[range(64,88)]
    data = pd.read_parquet(V8/"data").sort_values("index").set_index("index")
    info = json.loads((V8/"meta/info.json").read_text())
    top, wrist = (first_images(eps, info, k) for k in ("top", "wrist"))
    predict = position_predictor()
    projection = fit()
    rows = []
    for t in new.itertuples(index=False):
        i = t.episode + 63
        states = np.stack(data[data.episode_index == i]["observation.state"])
        q = states[0]
        grip = (features(states[[close(states)]]) @ projection)[0]
        target = np.array([getattr(t,t.target+k) for k in "xy"])
        pred = predict(top[i], wrist[i], q, t.target)
        rows.append(dict(序号=t.episode,布局=t.layout,指令="红" if t.target=="r" else "蓝",目标点=t.site,
                         目标x=target[0],目标y=target[1],首帧预测x=pred[0],首帧预测y=pred[1],
                         首帧误差px=np.linalg.norm(pred-target),示教估算闭爪x=grip[0],示教估算闭爪y=grip[1]))
    result = pd.DataFrame(rows)
    b = result[result.目标点=="B"]
    comparisons = []
    for (c, _), group in b.groupby(["指令",(b.布局-1)//2]):
        left, right = group.sort_values("目标x").to_dict("records")
        i, j = left["序号"]+63, right["序号"]+63
        # Swap only the top view, holding one demonstration's wrist and state fixed.
        def controlled(k):
            state = data.loc[int(eps.at[k,"dataset_from_index"]), "observation.state"]
            return (predict(top[j], wrist[k], state, COLORS[c]) -
                    predict(top[i], wrist[k], state, COLORS[c]))[0]
        comparisons.append(dict(左侧示教=left["序号"],右侧示教=right["序号"],指令=c,
                                目标横移px=right["目标x"]-left["目标x"],
                                预测横移px=right["首帧预测x"]-left["首帧预测x"],
                                固定左侧示教腕图和关节后预测横移px=controlled(i),
                                固定右侧示教腕图和关节后预测横移px=controlled(j),
                                示教估算闭爪横移px=right["示教估算闭爪x"]-left["示教估算闭爪x"]))
    pairs = pd.DataFrame(comparisons)
    pairs.to_csv(DEST/"v8_horizontal.csv", index=False, encoding="utf-8-sig", float_format="%.2f")
    print(pairs.round(2).to_string(index=False))
    print(pairs.iloc[:,3:].median())
    return result


if __name__ == "__main__":
    new = examples()
    cov = coverage(pd.read_csv(OUT/"training.csv"), new)
    cov.to_csv(DEST/"v8_coverage.csv", index=False, encoding="utf-8-sig", float_format="%.2f")
    probe = replay(new)
    probe.to_csv(DEST/"v7_on_v8.csv", index=False, encoding="utf-8-sig", float_format="%.2f")
    print(probe.groupby("目标点")["首帧误差px"].agg(["count","median","mean","max"]))
