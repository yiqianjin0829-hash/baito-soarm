"""Make a separate, time-trimmed LeRobot v3 dataset for the 48 V5 fixed demonstrations.

Copy the MP4s verbatim. Only the time ranges referenced by the new metadata are
trained on. Rebuild parquet rows and statistics for the selected frames.
"""
import json
import shutil
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from lerobot.datasets.compute_stats import compute_episode_stats, get_feature_stats
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from v5_guide import plan

BASE = Path.home() / ".cache/huggingface/lerobot/local"
SOURCE = BASE / "red_blue_v5_fixed"
DEST = BASE / "red_blue_v5_fixed_trim"
FPS = 30


def bounds(action):
    # First major arm movement. Keep 0.3 s of context before it.
    moving = np.flatnonzero(np.abs(action[:, :5] - action[0, :5]).max(1) > 2)
    g = action[:, 5]
    opens = np.flatnonzero((g[1:] >= 12) & (g[:-1] < 12)) + 1
    closes = np.flatnonzero((g[1:] < 12) & (g[:-1] >= 12)) + 1
    if (not len(moving) or len(opens) != 2 or len(closes) != 2
            or not opens[0] < closes[0] < opens[1] < closes[1]):
        raise ValueError("Unexpected motion or gripper sequence. Check the demonstration manually.")
    start = max(0, int(moving[0]) - 9)
    end = min(len(g), int(opens[1]) + 31)  # include release and one second of lift
    if not start < opens[0] < closes[0] < opens[1] < end:
        raise ValueError("Cut would lose a task event.")
    return start, end


def image_stats(meta, episodes, cuts, key):
    # Decode each video once. Sample RGB channels from inside each retained interval.
    prefix = f"videos/{key}/"
    by_file = defaultdict(dict)
    for i, (a, b) in enumerate(cuts):
        row = episodes.iloc[i]
        path = meta.root / meta.video_path.format(video_key=key, chunk_index=row[prefix+"chunk_index"],
                                                  file_index=row[prefix+"file_index"])
        offset = round(row[prefix+"from_timestamp"] * FPS)
        for k in np.linspace(a, b - 1, 16, dtype=int):
            by_file[path][offset + k] = i
    samples = defaultdict(list)
    for path, wanted in by_file.items():
        with av.open(str(path)) as container:
            for frame in container.decode(video=0):
                k = round(frame.time * FPS)
                if k in wanted:
                    samples[wanted[k]].append(frame.to_ndarray(format="rgb24")[::4, ::4].copy())
    stats = []
    for i, (a, b) in enumerate(cuts):
        if len(samples[i]) != 16:
            raise ValueError(f"Missing frames for {key} in episode {i}")
        data = np.stack(samples[i]).transpose(0, 3, 1, 2)
        values = get_feature_stats(data, axis=(0, 2, 3), keepdims=True)
        result = {k: v.squeeze(0) / 255 for k, v in values.items() if k != "count"}
        result["count"] = np.array([b - a])
        stats.append(result)
    return stats


def build(dst):
    info = json.loads((SOURCE / "meta/info.json").read_text())
    rows = plan("fixed")
    if (info["fps"] != FPS or info["total_episodes"] != len(rows)
            or json.loads((SOURCE / "meta/v5_plan.json").read_text()) != rows):
        raise ValueError("Expected the complete V5 fixed dataset.")
    tasks = pd.read_parquet(SOURCE / "meta/tasks.parquet").sort_values("task_index").index.tolist()
    episodes = pd.read_parquet(SOURCE / "meta/episodes").sort_values("episode_index").reset_index(drop=True)
    data = pd.read_parquet(SOURCE / "data").sort_values("index").reset_index(drop=True)
    cuts = []
    for i, row in enumerate(rows):
        d = data[data.episode_index == i]
        label = "red" if row["指令"] == "r" else "blue"
        if (len(d) != episodes.iloc[i].length or not np.array_equal(d.frame_index, np.arange(len(d)))
                or not (d.task_index == tasks.index(f"Put the {label} block into the tape roll")).all()):
            raise ValueError(f"Check episode {i} indexing or task.")
        cuts.append(bounds(np.stack(d.action)))
    repo = "local/" + DEST.name
    meta = LeRobotDatasetMetadata.create(repo, FPS, info["features"], robot_type=info["robot_type"], root=dst)
    meta.save_episode_tasks(tasks)
    shutil.copytree(SOURCE / "videos", dst / "videos")
    schema = pq.read_schema(next(SOURCE.glob("data/*/*.parquet")))
    write_trimmed(meta, episodes, cuts, data, schema, tasks, "v5_cuts.csv")


def write_trimmed(meta, episodes, cuts, data, schema, tasks, cut_file):
    """Reindex the selected frames and verify each episode through the training loader."""
    dst, repo = meta.root, meta.repo_id
    stats = {key: image_stats(meta, episodes, cuts, key) for key in meta.video_keys}
    path = dst / meta.data_path.format(chunk_index=0, file_index=0)
    path.parent.mkdir(parents=True)
    with pq.ParquetWriter(path, schema) as writer:
        for i, (a, b) in enumerate(cuts):
            row = episodes.iloc[i]
            d = data[data.episode_index == i].iloc[a:b].copy()
            d["frame_index"] = np.arange(len(d))
            d["timestamp"] = (d.frame_index / FPS).astype("float32")
            d["index"] = np.arange(len(d)) + meta.total_frames
            writer.write_table(pa.Table.from_pandas(d, schema=schema, preserve_index=False))
            ep_stats = compute_episode_stats({k: np.stack(d[k]) for k in d}, meta.features)
            fields = {"data/chunk_index": 0, "data/file_index": 0}
            for key in meta.video_keys:
                prefix = f"videos/{key}/"
                for part in ("chunk_index", "file_index"):
                    fields[prefix+part] = int(row[prefix+part])
                base = round(FPS * row[prefix+"from_timestamp"])
                fields[prefix+"from_timestamp"] = (base + a) / FPS
                fields[prefix+"to_timestamp"] = (base + b) / FPS
                ep_stats[key] = stats[key][i]
            meta.save_episode(i, len(d), [tasks[int(d.task_index.iloc[0])]], ep_stats, fields)
    meta.finalize()
    pd.DataFrame(cuts, columns=["source_start", "source_end_exclusive"]).to_csv(
        dst / "meta" / cut_file, index_label="episode_index")
    ds = LeRobotDataset(repo, root=dst)
    if len(ds) != sum(b - a for a, b in cuts):
        raise ValueError("Frame count mismatch.")
    for i, (a, b) in enumerate(cuts):
        for offset in (0, b - a - 1):
            item = ds[int(ds.meta.episodes[i]["dataset_from_index"]) + offset]
            original = data.iloc[episodes.iloc[i].dataset_from_index + a + offset]
            np.testing.assert_array_equal(item["action"].numpy(), original.action)
            if item["task"] != tasks[int(original.task_index)]:
                raise ValueError(f"Task mismatch in episode {i}")
    print(f"{len(cuts)} episodes, {len(data)} -> {len(ds)} frames")


if __name__ == "__main__":
    if DEST.exists():
        raise SystemExit(f"Already exists, leaving intact: {DEST}")
    with TemporaryDirectory(dir=BASE) as tmp:
        target = Path(tmp) / DEST.name
        build(target)
        target.rename(DEST)
        print(DEST)
