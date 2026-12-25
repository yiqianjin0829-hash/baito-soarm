"""V9 training only. Keep the V8 sampler and loss, hide early wrist tokens."""
import numpy as np
import torch

from v8_pairs import BINS, PAIRS

TOP = "observation.images.camera1"
WRIST = "observation.images.camera2"
MASK = WRIST + "_padding_mask"
EARLY_BINS = 4
PROBABILITY = 0.40
SEED = 9001


class WristDropout:
    settings = dict(camera=WRIST, early_bins=EARLY_BINS, bins=BINS,
                    probability=PROBABILITY, paired=True, seed=SEED)

    def __init__(self, plan):
        self.phase = plan.phase
        self.step = 0
        self.counts = np.zeros(3, dtype=int)
        print(f"V9 wrist dropout {self.settings}, eligible frames "
              f"{self.eligible(self.phase).sum()}/{len(self.phase)}", flush=True)

    @staticmethod
    def eligible(phase):
        return (phase >= 0) & (phase < EARLY_BINS)

    def sample(self, indices, step):
        phase = self.phase[indices]
        if (len(phase) < 2*PAIRS or np.any(phase[:2*PAIRS:2] != phase[1:2*PAIRS:2])
                or np.any(phase[:2*PAIRS] < 0)):
            raise ValueError("V9 expected phase-matched pairs")
        # Independent of torch's diffusion noise, image transforms and loader workers.
        rng = np.random.default_rng([SEED, step])
        draw = rng.random(len(phase))
        draw[1:2*PAIRS:2] = draw[:2*PAIRS:2]
        allowed = self.eligible(phase)
        return allowed, allowed & (draw < PROBABILITY)

    def apply(self, batch, indices):
        if WRIST not in batch or TOP not in batch or len(batch[WRIST]) != len(indices):
            raise ValueError("Expected V8 overhead and wrist observations after renaming")
        self.step += 1
        allowed, drop = self.sample(indices, self.step)
        keep = torch.as_tensor(~drop, device=batch[WRIST].device)
        # SmolVLA's per-camera padding mask uses True for visible image tokens.
        if MASK in batch:
            if batch[MASK].shape != keep.shape:
                raise ValueError("Unexpected wrist padding mask shape")
            keep = keep & batch[MASK].bool()
        batch[MASK] = keep
        self.counts += [int(drop.sum()), int(allowed.sum()), len(indices)]
        if self.step <= 2 or self.step % 50 == 0:
            masked, early, total = self.counts
            print(f"V9 step={self.step} wrist_masked={masked} early={early} "
                  f"total={total} rate_early={masked/max(1,early):.2%}", flush=True)
            self.counts.fill(0)


if __name__ == "__main__":
    from train_v8_relative import main
    main(wrist_dropout=WristDropout)
