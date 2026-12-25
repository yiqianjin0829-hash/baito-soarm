"""Check that V8 retains the original data and audit both blocks in new demos."""
import json
from pathlib import Path

import av
import numpy as np
import pandas as pd

from pairing_test import wrist_pixels
from v5_guide import plan
from v7_positions import ROOT as V7, locate

V8 = V7.with_name("red_blue_v8_mix")
OUTPUT = Path(__file__).resolve().parent / "results/v8_research/supplement_check.csv"


def check_reuse(data):
    old = pd.read_parquet(V7 / "data").sort_values("index")
    for column in old:
        np.testing.assert_array_equal(np.stack(old[column]), np.stack(data[column].iloc[:len(old)]))
    tags = np.load(V8 / "meta/v7_target_xy.npy")
    np.testing.assert_array_equal(np.load(V7 / "meta/v7_target_xy.npy"), tags[:len(old)])
    print(f"V7 原有 {len(old)} 帧的动作、状态、索引、任务及位置标签一致。")


def first_images(ep, info, camera):
    key = "observation.images." + camera
    prefix = f"videos/{key}/"
    files = {}
    for i, row in ep.iterrows():
        path = V8 / info["video_path"].format(video_key=key, chunk_index=int(row[prefix+"chunk_index"]),
                                              file_index=int(row[prefix+"file_index"]))
        stamp = round(row[prefix+"from_timestamp"]*info["fps"])
        files.setdefault(path, {})[stamp] = i
    result = {}
    for path, wanted in files.items():
        with av.open(str(path)) as stream:
            for frame in stream.decode(video=0):
                stamp = round(frame.time * info["fps"])
                if stamp in wanted:
                    result[wanted.pop(stamp)] = frame.to_ndarray(format="rgb24")
                if not wanted:
                    break
        if wanted:
            raise ValueError(f"缺失视频帧 {path} {wanted}")
    return result


def main():
    data = pd.read_parquet(V8 / "data").sort_values("index")
    check_reuse(data)
    info = json.loads((V8 / "meta/info.json").read_text())
    eps = pd.read_parquet(V8 / "meta/episodes").set_index("episode_index").loc[range(64, 88)]
    top, wrist = (first_images(eps, info, camera) for camera in ("top", "wrist"))
    rows = []
    for i, row in enumerate(plan("v8"), 64):
        d = data[data.episode_index == i]
        action = np.stack(d.action)[:, 5]
        state = np.stack(d["observation.state"])[:, 5]
        closed = np.flatnonzero((action[:-1] >= 12) & (action[1:] < 12))[0] + 1
        released = np.flatnonzero((action[:-1] < 12) & (action[1:] >= 12))[1] + 1
        grip = np.median(state[(closed+released)//2-3:(closed+released)//2+4])
        target = row[row["目标点"]+"点颜色"]
        record = dict(序号=i-63, 布局=row["布局"], 指令=target, 目标点=row["目标点"], 帧数=len(d),
                      腕部首帧目标色像素=wrist_pixels(wrist[i], target), 搬运中夹爪开度=grip)
        notes = []
        for p in "AB":
            color = row[p+"点颜色"]
            result = locate(top[i], "r" if color == "红" else "b")
            if result is None:
                notes.append(p+"点未检出")
                continue
            expected = np.array([row[p+"点x"], row[p+"点y"]])
            record[p+"点颜色"] = color
            record[p+"点x"], record[p+"点y"] = result[0]
            error = np.abs(result[0]-expected).max()
            record[p+"点最大单轴偏差px"] = error
            if error > 8:
                notes.append(p+"点偏差超过8px")
        if not 9 <= grip <= 17:
            notes.append("核查夹持")
        record["需复核"] = "、".join(notes)
        rows.append(record)
    audit = pd.DataFrame(rows)
    audit.to_csv(OUTPUT, index=False, encoding="utf-8-sig", float_format="%.2f")
    print(audit.groupby(["指令","目标点"])["帧数"].agg(["size", "sum"]))
    print(audit[["A点最大单轴偏差px","B点最大单轴偏差px","搬运中夹爪开度"]].agg(["min","median","max"]))
    flagged = audit[audit["需复核"] != ""]
    print(f"需复核 {len(flagged)}/{len(rows)}")
    if not flagged.empty:
        print(flagged.to_string(index=False))
    print(OUTPUT)


if __name__ == "__main__":
    main()
