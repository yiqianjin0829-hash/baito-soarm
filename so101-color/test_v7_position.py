"""CPU checks for the V7 auxiliary objective and its training-only weights."""
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import load_file, save_file

from train_v7_position import PositionHead, attach, loss_xy


class PositionTests(unittest.TestCase):
    def test_no_labels(self):
        pred = torch.zeros(3, 2, requires_grad=True)
        labels = torch.zeros(3, 3)
        loss, err = loss_xy(pred, labels)
        self.assertEqual((loss.item(), err.item()), (0, 0))
        loss.backward()
        self.assertEqual(pred.grad.abs().sum().item(), 0)

    def test_pixel_units_and_mask(self):
        labels = torch.tensor([[323., 294., 1.], [0., 0., 0.]])
        pred = torch.zeros(2, 2, requires_grad=True)
        loss, err = loss_xy(pred, labels)
        self.assertEqual(err.item(), 5)
        loss.backward()
        self.assertGreater(pred.grad[0].norm().item(), 0)
        self.assertEqual(pred.grad[1].norm().item(), 0)

    def test_token_mask(self):
        head = PositionHead(8)
        prefix = torch.randn(2, 5, 8)
        actions = torch.randn(2, 4, 8)
        mask = torch.ones(2, 9, 9, dtype=torch.bool).tril()
        mask[:, :, 3] = False
        pos = torch.arange(9)[None, :].expand(2, -1)

        def core(inputs_embeds, attention_mask, position_ids):
            self.assertTrue(torch.equal(mask, attention_mask[:, :9, :9]))
            self.assertTrue(torch.equal(pos, position_ids[:, :9]))
            self.assertFalse(attention_mask[:, :9, 9].any())
            self.assertFalse(attention_mask[:, 9, 5:9].any())
            self.assertTrue(torch.equal(attention_mask[:, 9, :5], mask[:, 5, :5]))
            self.assertTrue(attention_mask[:, 9, 9].all())
            return inputs_embeds, None

        outputs, _ = head(core, [prefix, actions], mask, pos)
        self.assertTrue(torch.equal(outputs[1], actions))

    def test_save_separately(self):
        class Policy(nn.Module):
            def _save_pretrained(self, directory):
                save_file(self.state_dict(), str(directory/'model.safetensors'))

        policy = Policy()
        policy.model = nn.Module()
        policy.model.action_out_proj = nn.Linear(8, 6)
        policy.model.vlm_with_expert = nn.Module()
        policy.model.vlm_with_expert.expert_hidden_size = 8
        base = set(policy.state_dict())
        attach(policy)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            policy._save_pretrained(directory)
            self.assertEqual(set(load_file(str(directory/'model.safetensors'))), base)
            restored = PositionHead(8)
            restored.load_state_dict(load_file(str(directory/'v7_position.safetensors')))
            self.assertTrue(torch.equal(restored.query, policy.position_head.query))


if __name__ == "__main__":
    unittest.main()
