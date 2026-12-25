"""V8 frame order. Slots (0,1) and (2,3) form two independent pairs."""
import csv
from pathlib import Path

import numpy as np
import pandas as pd

PAIR_FILE = Path(__file__).parent / "results/v8_research/v8_relative_pairs.csv"
BATCH = 16
PAIRS = 2
BINS = 9


class PairPlan:
    def __init__(self, root):
        self.xy = np.load(root / "meta/v7_target_xy.npy")
        episodes = pd.read_parquet(root / "meta/episodes").sort_values("episode_index")
        audit = pd.read_csv(root / "meta/v7_position_audit.csv").sort_values("episode_index")
        self.starts = episodes.dataset_from_index.to_numpy(dtype=int)
        self.ends = episodes.dataset_to_index.to_numpy(dtype=int)
        self.n = len(self.xy)
        if (self.xy.shape != (13447, 3) or not np.isfinite(self.xy).all()
                or not np.isin(self.xy[:, 2], (0, 1)).all()
                or not np.array_equal(episodes.episode_index, np.arange(88))
                or not np.array_equal(audit.episode_index, np.arange(88))
                or not np.array_equal(np.r_[self.starts, self.n], np.r_[0, self.ends])
                or audit.source.iloc[64:].tolist() != ["red_blue_v8_supplement"] * 24
                or audit.source_episode.iloc[64:].tolist() != list(range(24))):
            raise ValueError("V8 frame order or source mismatch")
        tasks = ["Put the red block into the tape roll", "Put the blue block into the tape roll"]
        self.color = np.array([tasks.index(t) for t in audit.task])
        self.ep = np.repeat(np.arange(88), self.ends-self.starts)
        self.phase = np.full(self.n, -1)
        self.frames = []
        for i, (a, b) in enumerate(zip(self.starts, self.ends)):
            ids = a + np.flatnonzero(self.xy[a:b, 2])
            if len(ids) != audit.labeled_frames.iloc[i] or len(ids) < 3*BINS:
                raise ValueError(f"Unexpected valid frame count in episode {i}")
            if not np.allclose(self.xy[ids, :2], [audit.x.iloc[i], audit.y.iloc[i]], atol=0.01):
                raise ValueError(f"Target mismatch in episode {i}")
            # Same ninth of the valid pre-grasp frames. Never pair a release with an approach.
            self.phase[ids] = np.arange(len(ids))*BINS//len(ids)
            self.frames.append(ids)
        self.controls = {}
        with PAIR_FILE.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                i, j = [63 + int(row[key]) for key in ("示教i","示教j")]
                color = ("红", "蓝").index(row["指令"])
                kind = ("移动目标块", "移动干扰块").index(row["按计划变化的方块"])
                if not 64 <= i < j < 88 or not self.color[i] == self.color[j] == color:
                    raise ValueError("Invalid control pair")
                # Only the IDs and grouping are used. Supervision comes from measured positions.
                self.controls[i, j] = kind
        if (list(self.controls.values()).count(0), list(self.controls.values()).count(1)) != (18, 18):
            raise ValueError("Missing V8 controls")

    def order(self, seed, epoch):
        rng = np.random.default_rng([seed, epoch])
        free = np.ones(self.n, dtype=bool)
        controls = [[], []]
        pool = []
        for phase in range(BINS):
            buckets = [rng.permutation(ids[self.phase[ids] == phase]).tolist() for ids in self.frames]
            for (i, j), kind in self.controls.items():
                controls[kind].append((buckets[i].pop(), buckets[j].pop()))
            for color in (0, 1):
                ids = [k for i in np.flatnonzero(self.color == color) for k in buckets[i]]
                rng.shuffle(ids)
                while ids:
                    a = ids.pop()
                    # Leave unmatched frames for ordinary behavior cloning.
                    j = next((j for j in range(len(ids)-1, -1, -1) if self.ep[ids[j]] != self.ep[a]), None)
                    if j is not None:
                        pool.append((a, ids.pop(j)))
        batches = (self.n+BATCH-1)//BATCH
        rng.shuffle(pool)
        # For controlled batches, join one moving-target and one moving-distractor pair.
        for group in controls:
            rng.shuffle(group)
        selected = list(zip(*controls, strict=True))
        needed = batches-len(selected)
        if len(pool) < needed*PAIRS:
            raise ValueError("Too few eligible frame pairs")
        pairs = np.concatenate([np.array(selected), np.array(pool[:needed*PAIRS]).reshape(needed,PAIRS,2)])
        rng.shuffle(pairs)
        free[pairs] = False
        rest = rng.permutation(np.flatnonzero(free))
        # The last seven frames include both pairs and three ordinary samples.
        result = np.empty(self.n, dtype=np.int64)
        is_pair = np.arange(self.n) % BATCH < 2*PAIRS
        result[is_pair] = pairs.ravel()
        result[~is_pair] = rest
        return result

    def kind(self, ids):
        a, b = ids[:2]
        i, j = self.ep[a], self.ep[b]
        if (i == j or self.color[i] != self.color[j] or self.phase[a] < 0
                or self.phase[a] != self.phase[b]):
            raise RuntimeError("Sampler lost pair alignment")
        return self.controls.get(tuple(sorted((i, j))), 2)


class PairSampler:
    """Implements LeRobot's non-streaming sampler protocol, including resume offsets."""
    def __init__(self, plan, starts, ends, *, seed, drop_n_first_frames, drop_n_last_frames,
                 episode_indices_to_use, absolute_to_relative_idx, shuffle):
        if (drop_n_first_frames or drop_n_last_frames or not shuffle
                or not np.array_equal(starts, plan.starts) or not np.array_equal(ends, plan.ends)
                or (episode_indices_to_use is not None and list(episode_indices_to_use) != list(range(88)))
                or (absolute_to_relative_idx and any(i != j for i,j in absolute_to_relative_idx.items()))):
            raise ValueError("V8 needs the complete local dataset in original order")
        self.plan, self.seed = plan, seed
        self.epoch = self.offset = 0

    def __len__(self):
        return self.plan.n

    def load_state_dict(self, state):
        self.epoch, self.offset = state["epoch"], state["start_index"]
        if self.offset % BATCH:
            raise ValueError("Resume offset is not at a pair boundary")

    def __iter__(self):
        order = self.plan.order(self.seed, self.epoch)
        offset = self.offset
        self.epoch += 1
        self.offset = 0
        return iter(order[offset:].tolist())
