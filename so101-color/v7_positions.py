"""Build a per-frame top-camera target for the pre-grasp phase, before augmentation."""
import json
from pathlib import Path
from collections import defaultdict

import av
import cv2
import numpy as np
import pandas as pd

from v5_guide import plan

ROOT = Path.home()/".cache/huggingface/lerobot/local/red_blue_v7_mix"


def locate(rgb, color):
    # Use the same full-frame coordinates as the operator preview.
    h, s, v = cv2.split(cv2.cvtColor(rgb[180:405,235:430], cv2.COLOR_RGB2HSV))
    mask = (((h < 10) | (h > 170)) & (s > 112) & (v > 45) if color == "r" else
            (h > 98) & (h < 140) & (s > 92) & (v > 28))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    ids = np.flatnonzero((stats[:, 4] >= 250) & (stats[:, 4] <= 2300))
    ids = ids[ids > 0]
    if not len(ids):
        return None
    i = max(ids, key=lambda j: stats[j, 4])
    return centers[i] + [235, 180], stats[i, 4]


def make_labels(root, *, include_v8=False):
    info = json.loads((root/"meta/info.json").read_text())
    data = pd.read_parquet(root/"data").sort_values("index")
    episodes = pd.read_parquet(root/"meta/episodes").set_index("episode_index")
    sources = pd.read_csv(root/"meta/v7_sources.csv").set_index("episode_index")
    tasks = pd.read_parquet(root/"meta/tasks.parquet").sort_values("task_index").index.tolist()
    plans = {"red_blue_v5_fixed": plan("fixed"), "red_blue_v7_supplement": plan("v7")}
    if include_v8:
        plans["red_blue_v8_supplement"] = plan("v8")
    expected_count = 88 if include_v8 else 64
    if (len(episodes) != expected_count or info["fps"] != 30
            or not np.array_equal(data["index"], np.arange(len(data)))):
        raise ValueError(f"Expected {expected_count} contiguous episodes at 30 Hz.")
    key = "observation.images.top"
    prefix = f"videos/{key}/"
    wanted = defaultdict(dict)
    centers = {}
    xy = np.zeros((len(data), 3), dtype=np.float32)
    for ep, row in episodes.iterrows():
        source = sources.loc[ep]
        spec = plans[source.source][source.source_episode]
        color, p = spec["指令"], spec["目标点"]
        expected = np.array([spec[p+"点x"], spec[p+"点y"]])
        task = "Put the " + ("red" if color == "r" else "blue") + " block into the tape roll"
        a, b = int(row.dataset_from_index), int(row.dataset_to_index)
        part = data.iloc[a:b]
        if source.task != task or not (part.task_index == tasks.index(task)).all() or not (part.episode_index == ep).all():
            raise ValueError(f"Task alignment failed in episode {ep}")
        grip = np.stack(part.action)[:, 5]
        grasp = int(np.flatnonzero((grip[1:] < 12) & (grip[:-1] >= 12))[0]) + 1
        path = root/info["video_path"].format(video_key=key, chunk_index=int(row[prefix+"chunk_index"]),
                                               file_index=int(row[prefix+"file_index"]))
        base = round(row[prefix+"from_timestamp"]*30)
        # Stop 0.4 s before closing. Also reject occlusion or motion in the remaining frames.
        for t in range(grasp-12):
            wanted[path][base+t] = (a+t, ep, color, expected, t)
    for path, indices in wanted.items():
        with av.open(str(path)) as video:
            for frame in video.decode(video=0):
                item = indices.pop(round(frame.time*30), None)
                if item is None:
                    continue
                idx, ep, color, expected, t = item
                obs = locate(frame.to_ndarray(format="rgb24"), color)
                if t == 0:
                    if obs is None or np.max(abs(obs[0]-expected)) > 8:
                        raise ValueError(f"Check first-frame target, episode {ep}: {obs} vs {expected}")
                    centers[ep] = obs
                point, area = centers[ep]
                if obs is not None and np.linalg.norm(obs[0]-point) <= 4 and 0.75*area <= obs[1] <= 1.25*area:
                    xy[idx] = [*point, 1]
                if not indices:
                    break
        if indices:
            raise ValueError(f"Missing frames in {path}")
    audit = sources.copy()
    audit["x"], audit["y"] = np.array([centers[i][0] for i in audit.index]).T
    audit["labeled_frames"] = [int(xy[int(r.dataset_from_index):int(r.dataset_to_index),2].sum())
                               for _,r in episodes.iterrows()]
    if audit.labeled_frames.min() < 1:
        raise ValueError("Empty episode labels")
    print(audit.groupby(["source","task"]).labeled_frames.agg(["size","sum","min","max"]))
    print(f"Position labels: {int(xy[:,2].sum())}/{len(xy)} frames")
    audit.to_csv(root/"meta/v7_position_audit.csv")
    np.save(root/"meta/v7_target_xy.npy", xy)


if __name__ == "__main__":
    make_labels(ROOT)
