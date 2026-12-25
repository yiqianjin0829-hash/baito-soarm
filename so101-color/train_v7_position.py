"""Training-only target-location query sharing SmolVLA's trainable action expert."""
import json
import os
import shutil
from pathlib import Path
import sys

import numpy as np
from safetensors.torch import save_file, load_file
import torch
from torch import nn
from torch.nn import functional as F

WEIGHT = 0.1
SCALE = 64.0
CENTER = (320., 290.)


class PositionHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128), nn.SiLU(), nn.Linear(128, 2))

    def forward(self, core, inputs_embeds, attention_mask, position_ids, **kwargs):
        prefix, action = inputs_embeds
        p = prefix.shape[1]
        # A separate query reads the same valid prefix, never noisy actions. Action
        # tokens also cannot see the query, so deployment retains the stock API.
        mask = F.pad(attention_mask, (0, 1, 0, 1), value=False)
        mask[:, -1, :p] = attention_mask[:, p, :p]
        mask[:, -1, -1] = True
        pos = torch.cat((position_ids, position_ids[:, p:p+1]), dim=1)
        q = self.query.to(action.dtype).expand(action.shape[0], -1, -1)
        outputs, cache = core(inputs_embeds=[prefix, torch.cat((action, q), dim=1)],
                              attention_mask=mask, position_ids=pos, **kwargs)
        self.prediction = self.readout(outputs[1][:, -1, :].float())
        return [outputs[0], outputs[1][:, :-1, :]], cache


def loss_xy(pred, labels):
    target = (labels[:, :2] - labels.new_tensor(CENTER)) / SCALE
    valid = labels[:, 2]
    denom = valid.sum().clamp_min(1)
    err = F.smooth_l1_loss(pred, target, reduction="none", beta=0.5).mean(dim=1)
    px = (pred.detach() - target).norm(dim=1) * SCALE
    return (err*valid).sum()/denom, (px*valid).sum()/denom


def attach(policy, check=False, *, relative=None, start_step=0):
    expert = policy.model.vlm_with_expert
    head = PositionHead(expert.expert_hidden_size).to(policy.model.action_out_proj.weight.device)
    policy.position_head = head
    old_core = expert.forward
    old_forward = policy.forward
    old_save = policy._save_pretrained
    steps = start_step
    window = []
    verified = False

    def core(**kwargs):
        if kwargs.get("use_cache") or kwargs["inputs_embeds"][0] is None or kwargs["inputs_embeds"][1] is None:
            return old_core(**kwargs)
        result = head(old_core, **kwargs)
        if check and not verified:
            with torch.no_grad():
                ref = old_core(**kwargs)
                # Appending a masked token changes GEMM shapes (TF32/BF16 rounding).
                # Check the shape change separately from exact information isolation.
                proj = policy.model.action_out_proj
                actual, orig = [proj(v[0][1].float())[..., :6] for v in (result, ref)]
                err = (actual-orig).square().mean().sqrt()
                print(f"CHECK projection RMSE vs stock={float(err):.6g} "
                      f"vs RMS={float(orig.square().mean().sqrt()):.6g}", flush=True)
                if err > 0.02 * orig.square().mean().sqrt():
                    raise RuntimeError("Action prediction drift exceeds 2% relative RMS")
                prefix, actions = kwargs["inputs_embeds"]
                alternate = dict(kwargs, inputs_embeds=[prefix, -actions])
                pred = head.prediction
                head(old_core, **alternate)
                torch.testing.assert_close(pred, head.prediction, rtol=1e-5, atol=1e-5)
                other = PositionHead(expert.expert_hidden_size).to(head.query.device)
                other.query.copy_(-head.query)
                masked = other(old_core, **kwargs)
                torch.testing.assert_close(result[0][1], masked[0][1], rtol=0, atol=0)
                head.prediction = pred
                print("CHECK action and position mask isolation in both directions", flush=True)
        return result

    def forward(batch, *args, **kwargs):
        nonlocal steps, verified
        base, metrics = old_forward(batch, *args, **kwargs)
        labels = batch["v7_target_xy"]
        pred = head.prediction
        head.prediction = None
        xy, px = loss_xy(pred, labels)
        if base.ndim != 0:
            raise ValueError("V7 expects default scalar action loss")
        total = base + WEIGHT * xy
        if relative is not None:
            total = total + relative(pred, labels, batch, metrics, steps+1, expert)
        n = int(labels[:, 2].sum())
        if not verified and n:
            shared = next(p for name, p in expert.lm_expert.named_parameters()
                          if p.requires_grad and "self_attn.q_proj.weight" in name)
            grads = torch.autograd.grad(xy, (shared, head.query, head.readout[-1].weight), retain_graph=True)
            norms = [float(g.norm()) for g in grads]
            if not all(np.isfinite(x) and x > 0 for x in norms):
                raise RuntimeError(f"Invalid position gradients {norms}")
            print(f"CHECK position gradients shared expert / query / readout: {norms}", flush=True)
            verified = True
        if not torch.isfinite(total):
            raise FloatingPointError("Nonfinite joint loss")
        steps += 1
        metrics.update(loss=float(total.detach()), action_loss=float(base.detach()), position_loss=float(xy.detach()))
        window.append([metrics['action_loss'], metrics['position_loss'], float(px)*n, n])
        if steps <= 2 or steps % 25 == 0:
            a, b, c, count = np.asarray(window).sum(axis=0)
            version = getattr(relative, "version", "V8") if relative is not None else "V7"
            print(f"{version} step={steps} action={a/len(window):.5f} pos={b/len(window):.5f} "
                  f"weight={WEIGHT} target_err_px={c/max(count,1):.2f} labeled={int(count)}", flush=True)
            window.clear()
        return total, metrics

    def save(directory):
        # Keep model.safetensors directly loadable by an unmodified SmolVLA policy.
        del policy.position_head
        try:
            old_save(directory)
        finally:
            policy.position_head = head
        save_file(head.state_dict(), str(Path(directory)/"v7_position.safetensors"))
        (Path(directory)/"v7_position.json").write_text(json.dumps(
            dict(weight=WEIGHT, center=CENTER, scale=SCALE, step=steps, units="top-camera pixels")))
        print(f"Position head saved at step={steps}", flush=True)

    expert.forward = core
    policy.forward = forward
    policy._save_pretrained = save
    return policy


def main():
    from lerobot.scripts import lerobot_train as train
    root = Path(next(arg.split("=", 1)[1] for arg in sys.argv if arg.startswith("--dataset.root=")))
    table = torch.from_numpy(np.load(root/"meta/v7_target_xy.npy"))
    if table.shape != (json.loads((root/"meta/info.json").read_text())["total_frames"], 3):
        raise ValueError("Target table mismatches V7")
    factory = train.make_policy
    process = train._preprocess_dataset_batch
    check = "--steps=2" in sys.argv

    def build(*args, **kwargs):
        policy = attach(factory(*args, **kwargs), check=check)
        if kwargs.get("pretrained_path"):
            path = Path(kwargs["pretrained_path"])/"v7_position.safetensors"
            policy.position_head.load_state_dict(load_file(str(path)))
        return policy

    def prepare(batch, *args, **kwargs):
        ids = batch["index"].reshape(-1)
        result = process(batch, *args, **kwargs)
        result["v7_target_xy"] = table[ids.cpu()].to(result["action"].device)
        return result

    train.make_policy = build
    train._preprocess_dataset_batch = prepare
    if os.getenv("V7_CHECKPOINT_DIR"):
        save_local = train.save_checkpoint
        def persist(checkpoint_dir, *args, **kwargs):
            save_local(checkpoint_dir, *args, **kwargs)
            src = Path(checkpoint_dir)
            dst = Path(os.environ["V7_CHECKPOINT_DIR"]) / src.name
            if not (src/"pretrained_model/v7_position.safetensors").is_file():
                raise RuntimeError("Missing V7 position weights")
            shutil.copytree(src, dst, copy_function=shutil.copyfile)
            (dst/"COMPLETE").write_text(src.name)
            print(f"Checkpoint persisted: {dst}", flush=True)
        train.save_checkpoint = persist
    train.main()


if __name__ == "__main__":
    main()
