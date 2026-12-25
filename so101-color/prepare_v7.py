"""Assemble 16 V5 picks and 48 full V7 demonstrations in a new local dataset."""
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

from prepare_v5 import BASE, FPS, SOURCE, bounds, write_trimmed
from v5_guide import plan

NEW = BASE / "red_blue_v7_supplement"
DEST = BASE / "red_blue_v7_mix"
SELECTION = Path(__file__).with_name("results") / "smolvla_v7_reuse16.csv"
TASKS = ["Put the red block into the tape roll", "Put the blue block into the tape roll"]


def selected_ids():
    selected = pd.read_csv(SELECTION)
    ids = selected.iloc[:, 0].tolist()
    fixed = plan("fixed")
    if len(set(ids)) != 16 or len(ids) != 16 or not all(0 <= i < 48 for i in ids):
        raise ValueError("Expected 16 distinct V5 IDs")
    pairs = [(fixed[i]["指令"], fixed[i]["目标点"]) for i in ids]
    if any(pairs.count((c, p)) != 4 for c in "rb" for p in "AB"):
        raise ValueError("Unbalanced V5 selection")
    return ids


def load_source(root, stage, ids):
    rows = plan(stage)
    info = json.loads((root / "meta/info.json").read_text())
    manifest = f"{stage}_plan.json" if stage in ("v7", "v8") else "v5_plan.json"
    if (info["fps"] != FPS or info["total_episodes"] != len(rows)
            or json.loads((root / "meta" / manifest).read_text()) != rows):
        raise ValueError(f"{root.name} 尚未录完或与计划不一致，已保存 {info['total_episodes']}/{len(rows)}")
    names = pd.read_parquet(root / "meta/tasks.parquet").sort_values("task_index").index.tolist()
    episodes = pd.read_parquet(root / "meta/episodes").set_index("episode_index")
    data = pd.read_parquet(root / "data").sort_values("index")
    if len(episodes) != len(rows) or len(data) != info["total_frames"]:
        raise ValueError("请先正常结束录制，等待文件写完")
    parts = []
    for i in ids:
        ep = episodes.loc[i].copy()
        d = data[data.episode_index == i].copy()
        task = "rb".index(rows[i]["指令"])
        if (len(d) != ep.length or not np.array_equal(d.frame_index, np.arange(len(d)))
                or not (d.task_index == names.index(TASKS[task])).all()):
            raise ValueError(f"{root.name} 第 {i+1} 条的帧序或任务不符")
        d["task_index"] = np.int64(task)
        act = np.stack(d.action)
        try:
            start, end = bounds(act)
        except ValueError as err:
            raise ValueError(f"{root.name} 第 {i+1} 条需核查夹爪动作，原始数据未改动") from err
        if stage == "fixed":
            # The tape roll changed position. Keep the old reach and grasp only.
            grip = act[:, 5]
            grasp = int(np.flatnonzero((grip[1:] < 12) & (grip[:-1] >= 12))[0]) + 1
            end = min(end, grasp + 7)
        parts.append((root, i, ep, d, (start, end)))
    return info, parts


def build(dst, sources):
    info = sources[0][0]
    if any(i["features"] != info["features"] or i["robot_type"] != info["robot_type"] for i, _ in sources):
        raise ValueError("相机或关节配置不一致")
    meta = LeRobotDatasetMetadata.create("local/" + dst.name, FPS, info["features"],
                                         robot_type=info["robot_type"], root=dst)
    meta.save_episode_tasks(TASKS)
    copies = {k: {} for k in meta.video_keys}
    episodes, frames, cuts, origins = [], [], [], []
    offset = 0
    for src, parts in sources:
        for root, i, ep, d, cut in parts:
            ep = ep.copy()
            d = d.copy()
            for key, paths in copies.items():
                prefix = f"videos/{key}/"
                path = root / src["video_path"].format(video_key=key, chunk_index=int(ep[prefix+"chunk_index"]),
                                                        file_index=int(ep[prefix+"file_index"]))
                if path not in paths:
                    idx = paths[path] = len(paths)
                    output = dst / meta.video_path.format(video_key=key, chunk_index=0, file_index=idx)
                    output.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, output)
                ep[prefix+"chunk_index"] = 0
                ep[prefix+"file_index"] = paths[path]
            ep["dataset_from_index"] = offset
            offset += len(d)
            ep["dataset_to_index"] = offset
            d["episode_index"] = np.int64(len(episodes))
            episodes.append(ep)
            frames.append(d)
            cuts.append(cut)
            origins.append((root.name, i, TASKS[int(d.task_index.iloc[0])]))
    schema = pq.read_schema(next(root.glob("data/*/*.parquet")))
    write_trimmed(meta, pd.DataFrame(episodes).reset_index(drop=True), cuts,
                  pd.concat(frames, ignore_index=True), schema, TASKS, "v7_cuts.csv")
    pd.DataFrame(origins, columns=["source", "source_episode", "task"]).to_csv(
        dst / "meta/v7_sources.csv", index_label="episode_index")


def main():
    if DEST.exists():
        raise SystemExit(f"已有训练副本，未覆盖 {DEST}")
    if not (NEW / "meta/info.json").is_file():
        raise SystemExit("V7 补录尚未开始")
    try:
        new = load_source(NEW, "v7", range(48))
        old = load_source(SOURCE, "fixed", selected_ids())
    except ValueError as err:
        raise SystemExit(str(err)) from err
    with TemporaryDirectory(dir=BASE) as work:
        out = Path(work) / DEST.name
        build(out, [old, new])
        out.rename(DEST)
    print(DEST)


if __name__ == "__main__":
    main()
