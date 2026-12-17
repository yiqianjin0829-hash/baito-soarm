"""Does a SmolVLA checkpoint actually follow the red/blue instruction? Offline, no robot needed.

The dataset is recorded in pairs: two episodes with the same block layout, one per colour. At frame 0 the
arm has not moved yet, so the instruction is the only cue telling the two apart. For each pair we predict
a chunk with each instruction and check which real trajectory (red episode / blue episode) it is closer to.

    python check_language.py ~/lerobot_outputs/train/smolvla_red_blue_v3/checkpoints/005000/pretrained_model [...more]
    python check_language.py --md results/language_check.md --label "v3 5k" <checkpoint>   # also append a table row

Reference (v2, expert-only training, 30k steps): red->red 29/40, blue->blue 25/40,
red-vs-blue prediction difference 4.9 deg while the real trajectories differ by ~8.6 deg.
"""
import sys

import numpy as np
import torch

REPO = "local/red_blue_into_tape_20261216_201938"
RENAME = {"observation.images.top": "observation.images.camera1",
          "observation.images.wrist": "observation.images.camera2"}
TASKS = {"red": "Put the red block into the tape roll", "blue": "Put the blue block into the tape roll"}


def main(paths, md=None, label=None):
    from pathlib import Path

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    ds = LeRobotDataset(REPO, root=Path.home() / ".cache/huggingface/lerobot" / REPO)
    ep = ds.meta.episodes
    start = lambda e: int(ep["dataset_from_index"][e])
    traj = lambda e: np.stack([np.asarray(x) for x in ds.hf_dataset[start(e):start(e) + 50]["action"]])[:, :5]
    colour = lambda e: "red" if "red" in ds[start(e)]["task"] else "blue"
    pairs = [(2 * k, 2 * k + 1) for k in range(ds.meta.total_episodes // 2)]
    true_diff = np.mean([np.abs(traj(a) - traj(b)).mean() for a, b in pairs])
    for path in paths:
        pol = SmolVLAPolicy.from_pretrained(path).to("cuda").eval()
        pre, post = make_pre_post_processors(
            pol.config, pretrained_path=path,
            preprocessor_overrides={"device_processor": {"device": "cuda"},
                                    "rename_observations_processor": {"rename_map": RENAME}})
        went = {c: 0 for c in TASKS}
        diffs = []
        for a, b in pairs:
            ref = {colour(a): traj(a), colour(b): traj(b)}
            f = ds[start(a)]
            base = {k: v.unsqueeze(0).cuda() for k, v in f.items() if k.startswith("observation.")}
            pred = {}
            for c, task in TASKS.items():
                pol.reset(); torch.manual_seed(0)
                with torch.no_grad():
                    pred[c] = post(pol.predict_action_chunk(pre({**base, "task": [task]}))).squeeze(0).cpu().numpy()[:, :5]
                d = {k: np.abs(pred[c] - v).mean() for k, v in ref.items()}
                went[c] += min(d, key=d.get) == c
            diffs.append(np.abs(pred["red"] - pred["blue"]).mean())
        n = len(pairs)
        print(f"{path}\n  red->red {went['red']}/{n}  blue->blue {went['blue']}/{n}  "
              f"red-vs-blue prediction diff {np.mean(diffs):.1f} deg (real trajectories differ {true_diff:.1f})", flush=True)
        if md:
            from datetime import datetime
            with open(md, "a") as fh:
                fh.write(f"| {datetime.now():%Y-%m-%d %H:%M} | {label or path} | {went['red']}/{n} | {went['blue']}/{n} "
                         f"| {np.mean(diffs):.1f} | {true_diff:.1f} |\n")
        del pol; torch.cuda.empty_cache()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--md", help="append one markdown table row per checkpoint to this file")
    ap.add_argument("--label")
    a = ap.parse_args()
    main(a.paths, a.md, a.label)
