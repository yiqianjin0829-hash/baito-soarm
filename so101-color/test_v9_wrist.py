"""No devices required. Test V9 training masks against local SmolVLA."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from train_v9_wrist import MASK, TOP, WRIST, WristDropout
from train_v8_relative import ROOT
from v8_pairs import BATCH, PairPlan


class WristTests(unittest.TestCase):
    def test_visible_means_true_for_installed_policy(self):
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        model = SimpleNamespace(config=SimpleNamespace(
            image_features=[TOP, WRIST], resize_imgs_with_padding=None, empty_cameras=1))
        phase = np.array([0, 0, 3, 3, 4, 8, -1])
        plan = WristDropout(SimpleNamespace(phase=phase))
        batch = {k: torch.rand(7, 3, 8, 8) for k in (TOP, WRIST)}
        original = {k: x.clone() for k, x in batch.items()}
        for _ in range(12):
            item = dict(batch)
            plan.apply(item, np.arange(7))
            _, masks = SmolVLAPolicy.prepare_images(model, item)
            self.assertTrue(masks[0].all())
            self.assertTrue(masks[1][4:].all())
            torch.testing.assert_close(masks[1], item[MASK])
            for key in original:
                torch.testing.assert_close(item[key], original[key])
            if not masks[1].all():
                break
        self.assertFalse(masks[1].all())
        self.assertNotIn(MASK, batch)
        item = dict(batch)
        item[MASK] = torch.zeros(7, dtype=torch.bool)
        plan.apply(item, np.arange(7))
        self.assertFalse(item[MASK].any())

    @unittest.skipUnless((ROOT/"meta/v7_target_xy.npy").exists(), "V8 data not installed")
    def test_epoch_and_resume(self):
        plan = PairPlan(ROOT)
        policy = WristDropout(plan)
        order = plan.order(1000, 0)
        eligible = dropped = 0
        for step, start in enumerate(range(0, len(order), BATCH), 1):
            ids = order[start:start+BATCH]
            allowed, mask = policy.sample(ids, step)
            np.testing.assert_array_equal(mask[:4:2], mask[1:4:2])
            self.assertFalse(mask[~allowed].any())
            self.assertTrue(np.all(plan.xy[ids[mask], 2] == 1))
            eligible += allowed.sum()
            dropped += mask.sum()
        self.assertEqual(eligible, 2152)
        self.assertLess(abs(dropped / eligible - 0.4), 0.05)
        resumed = WristDropout(plan)
        resumed.step = 50
        ids = order[50*BATCH:51*BATCH]
        batch = {k: torch.empty(BATCH) for k in (TOP, WRIST)}
        resumed.apply(batch, ids)
        np.testing.assert_array_equal(~batch[MASK].numpy(), policy.sample(ids, 51)[1])


if __name__ == "__main__":
    unittest.main()
