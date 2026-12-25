"""Tests for the V8 objective and the real local demonstration schedule."""
import json
from pathlib import Path
import tempfile
import unittest
from collections import Counter
from unittest.mock import patch

import numpy as np
import torch

from train_v8_relative import ROOT, SCALE, check_space, pause_after_checkpoint, relative_loss
from v8_pairs import BATCH, BINS, PAIRS, PairPlan, PairSampler


class LossTest(unittest.TestCase):
    def test_pause_requires_complete_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            def update(path):
                last = path.parent/"last"
                last.unlink(missing_ok=True)
                last.symlink_to(path.name)
            save = pause_after_checkpoint(update, 10000)
            save(Path(tmp)/"005000")
            p = Path(tmp)/"010000"
            (p/"pretrained_model").mkdir(parents=True)
            (p/"training_state").mkdir()
            for f in ("pretrained_model/v8_relative.json","training_state/training_step.json"):
                (p/f).write_text(json.dumps(dict(step=10000)))
            with self.assertRaises(RuntimeError):
                save(p)
            (p/"training_state/optimizer_state.safetensors").touch()
            with self.assertRaises(SystemExit) as stop:
                save(p)
            self.assertEqual(stop.exception.code,0)
            self.assertEqual((Path(tmp)/"last").resolve(),p)

    def test_common_offset_cancels(self):
        labels = torch.tensor([[280., 310., 1.], [320., 300., 1.]])
        pred = torch.tensor([[5., 8.], [45., -2.]])/SCALE
        self.assertEqual(relative_loss(pred.repeat(2,1), labels.repeat(2,1))[0].item(), 0)
        self.assertEqual(relative_loss(pred.flip(0).repeat(2,1), labels.flip(0).repeat(2,1))[1].sum().item(), 0)

    def test_wrong_direction_updates_both_and_excludes_other_frames(self):
        labels = torch.tensor([[280.,310.,1.], [320.,310.,1.], [300.,250.,1.], [300.,220.,1.], [0.,0.,0.]])
        pred = torch.zeros(5, 2, requires_grad=True)
        loss, px = relative_loss(pred, labels)
        self.assertEqual(px.tolist(), [40.,30.])
        expected = torch.nn.functional.smooth_l1_loss(torch.zeros(2,2),torch.tensor([[40.,0.],[0.,-30.]])/SCALE,beta=0.5)
        torch.testing.assert_close(loss,expected)
        loss.backward()
        self.assertGreater(pred.grad[0, 0].item(), 0)
        torch.testing.assert_close(pred.grad[0], -pred.grad[1])
        self.assertLess(pred.grad[2, 1].item(), 0)
        torch.testing.assert_close(pred.grad[2], -pred.grad[3])
        self.assertEqual(pred.grad[4].abs().sum().item(), 0)

    def test_stationary_target_penalizes_drift(self):
        labels = torch.tensor([[300., 270., 1.]]*2)
        pred = torch.tensor([[0., 0.], [3., -4.]])/SCALE
        loss, px = relative_loss(pred.repeat(2,1), labels.repeat(2,1))
        self.assertGreater(loss.item(), 0)
        self.assertEqual(px.tolist(), [5.,5.])

    @patch("train_v8_relative.shutil.disk_usage")
    def test_free_space(self, disk):
        disk.return_value.free = 7_000_000_000
        check_space(ROOT, 4)
        disk.return_value.free = 5_000_000_000
        with self.assertRaises(RuntimeError):
            check_space(ROOT, 4)


@unittest.skipUnless((ROOT/"meta/v7_target_xy.npy").exists(), "V8 data not installed")
class ScheduleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = PairPlan(ROOT)

    def sampler(self):
        return PairSampler(self.plan, self.plan.starts, self.plan.ends, seed=1000,
                           drop_n_first_frames=0, drop_n_last_frames=0,
                           episode_indices_to_use=None, absolute_to_relative_idx=None, shuffle=True)

    def test_all_epochs_and_control_groups(self):
        p = self.plan
        self.assertEqual((BATCH,PAIRS),(16,2))
        for epoch in range(24):
            order = p.order(1000, epoch)
            np.testing.assert_array_equal(np.sort(order), np.arange(p.n))
            controls = Counter()
            balanced = 0
            for i in range(0, len(order), BATCH):
                pairs = order[i:i+2*PAIRS].reshape(PAIRS,2)
                balanced += {p.kind(ids) for ids in pairs} == {0,1}
                for ids in pairs:
                    if p.kind(ids) < 2:
                        controls[tuple(sorted(p.ep[ids]))] += 1
            self.assertGreaterEqual(balanced,18*BINS)
            self.assertEqual(set(controls), set(p.controls))
            self.assertGreaterEqual(min(controls.values()), BINS)

    def test_resume_and_epoch_change(self):
        full = self.sampler()
        first, second = list(full), list(full)
        self.assertNotEqual(first, second)
        resumed = self.sampler()
        resumed.load_state_dict({"epoch": 1, "start_index": 64})
        self.assertEqual(list(resumed), second[64:])
        self.assertEqual(list(resumed), list(full))
        with self.assertRaises(ValueError):
            resumed.load_state_dict({"epoch": 2, "start_index": 1})


if __name__ == "__main__":
    unittest.main()
