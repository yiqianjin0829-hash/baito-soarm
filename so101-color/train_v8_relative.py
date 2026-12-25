"""Local V8 trainer. No extra policy inputs or history at inference time."""
from functools import partial
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file

from train_v7_position import SCALE, WEIGHT, attach
from v8_pairs import BATCH, PAIRS, PairPlan, PairSampler

ROOT = Path.home()/".cache/huggingface/lerobot/local/red_blue_v8_mix"
REL_WEIGHT = 0.1
SETTINGS = dict(relative_weight=REL_WEIGHT, absolute_weight=WEIGHT, scale=SCALE,
                dataset=ROOT.name, pairs_per_batch=PAIRS, batch_size=BATCH, version=2)
CHECKPOINT_BYTES = 1_360_000_000
RESERVE_BYTES = 1_000_000_000


def check_space(folder, count):
    free = shutil.disk_usage(folder).free
    required = CHECKPOINT_BYTES*count + RESERVE_BYTES
    print(f"磁盘可用 {free/1e9:.2f} GB，预计需要 {required/1e9:.2f} GB（含 1 GB 余量）", flush=True)
    if free < required:
        raise RuntimeError("保存空间不足。已保留此前的检查点，请腾出空间后再继续。")


def pause_after_checkpoint(update_last, pause_at):
    """Stop only after LeRobot has saved the full optimizer state and updated last."""
    def update(folder):
        update_last(folder)
        folder = Path(folder)
        if int(folder.name) != pause_at:
            return
        state = json.loads((folder/"training_state/training_step.json").read_text())
        aux = json.loads((folder/"pretrained_model/v8_relative.json").read_text())
        if (state["step"] != pause_at or aux["step"] != pause_at
                or (folder.parent/"last").resolve() != folder.resolve()
                or not (folder/"training_state/optimizer_state.safetensors").is_file()):
            raise RuntimeError("检查点尚未完整保存，请检查训练目录。")
        print(f"已保存第 {pause_at} 步并暂停。训练程序退出后可以开始实机测试。", flush=True)
        raise SystemExit(0)
    return update


def relative_loss(pred, labels):
    # pred has already been normalized by the position head's training convention.
    if len(pred) < 2*PAIRS or len(labels) != len(pred):
        raise ValueError("Incomplete relative supervision batch")
    predicted = pred[1:2*PAIRS:2]-pred[:2*PAIRS:2]
    measured = (labels[1:2*PAIRS:2,:2]-labels[:2*PAIRS:2,:2])/SCALE
    # Mean over pairs AND coordinates, so doubling the pairs leaves the loss scale unchanged.
    loss = F.smooth_l1_loss(predicted, measured, beta=0.5)
    return loss, (predicted.detach()-measured).norm(dim=1)*SCALE


class RelativeObjective:
    def __init__(self, version="V8"):
        self.version = version
        self.checked = False
        self.window = []
        self.clock = None

    def __call__(self, pred, labels, batch, metrics, step, expert):
        loss, err = relative_loss(pred, labels)
        if not self.checked:
            param = next(p for name,p in expert.lm_expert.named_parameters()
                         if p.requires_grad and "self_attn.q_proj.weight" in name)
            grad = torch.autograd.grad(loss, param, retain_graph=True)[0].norm().item()
            if not np.isfinite(grad) or grad <= 0:
                raise RuntimeError("Relative loss does not reach the shared action expert")
            print(f"CHECK relative gradient shared expert={grad:.6g}", flush=True)
            self.checked = True
        metrics.update(relative_loss=loss.detach().item(), relative_err_px=err.mean().item())
        for kind, px in zip(batch["v8_kind"], err.tolist(), strict=True):
            self.window.append((kind, metrics["relative_loss"], px))
        if step <= 2 or step % 25 == 0 or (os.getenv("V8_CHECK") and step > 50):
            rows = np.array(self.window)
            summary = []
            for i, name in enumerate(("target", "distractor", "other")):
                values = rows[rows[:,0] == i, 2]
                if len(values):
                    summary.append(f"{name}_px={values.mean():.2f}(n={len(values)})")
            now = time.monotonic()
            speed = "" if self.clock is None else f" s/step={(now-self.clock)*PAIRS/len(rows):.3f}"
            self.clock = now
            print(f"{self.version} step={step} relative={rows[:,1].mean():.5f} weight={REL_WEIGHT} "
                  + " ".join(summary) + speed, flush=True)
            self.window.clear()
        return REL_WEIGHT*loss


def main(*, wrist_dropout=None):
    from lerobot.scripts import lerobot_train as train
    if os.environ.get("HF_HUB_OFFLINE") != "1" or int(os.getenv("WORLD_SIZE","1")) != 1:
        raise ValueError("Use train_v8.sh on one local GPU in offline mode")
    version = "V9" if wrist_dropout else "V8"
    print(f"{version} 损失权重  动作=1.0  绝对位置={WEIGHT}  相对位置={REL_WEIGHT}", flush=True)
    plan = PairPlan(ROOT)
    dropout = wrist_dropout(plan) if wrist_dropout else None
    settings = dict(SETTINGS)
    if dropout:
        settings.update(version=3, wrist_dropout=dropout.settings)
    table = torch.from_numpy(plan.xy)
    original_policy = train.make_policy
    original_loaders = train.make_dataloaders
    original_process = train._preprocess_dataset_batch
    original_save = train.save_checkpoint
    short = bool(os.getenv("V8_CHECK"))
    pause_at = int(os.getenv("V8_PAUSE_AT", "0"))
    if pause_at:
        train.update_last_checkpoint = pause_after_checkpoint(train.update_last_checkpoint, pause_at)

    def build(*args, **kwargs):
        path = kwargs.get("pretrained_path")
        start = 0
        if path:
            saved = json.loads((Path(path)/"v8_relative.json").read_text())
            start = saved.pop("step")
            if saved != settings:
                raise ValueError(f"{version} checkpoint configuration mismatch")
        if dropout:
            dropout.step = start
        policy = attach(original_policy(*args, **kwargs), check=short and not start,
                        relative=RelativeObjective(version), start_step=start)
        if path:
            policy.position_head.load_state_dict(load_file(str(Path(path)/"v7_position.safetensors")))
            print(f"{version} 恢复位置分支 step={start}", flush=True)
        return policy

    def loaders(cfg, dataset, eval_dataset, step, parallel_dims):
        if pause_at and not (cfg.save_checkpoint and step < pause_at < cfg.steps
                             and pause_at % cfg.save_freq == 0):
            raise ValueError(f"当前已到 {step} 步，暂停步数必须是后续的检查点。")
        if (cfg.batch_size != BATCH or parallel_dims.dp_world_size != 1 or cfg.dataset.streaming
                or Path(cfg.dataset.root).resolve() != ROOT.resolve() or eval_dataset is not None
                or cfg.policy.push_to_hub or cfg.save_checkpoint_to_hub):
            raise ValueError(f"Requires local V8 dataset, single GPU, batch {BATCH}, no Hub publishing")
        print(f"{version} step={step} / {cfg.steps}, {plan.n} frames, {len(plan.controls)} controlled pairs, "
              f"batch={BATCH}, pairs_per_batch={PAIRS}",
              flush=True)
        if cfg.save_checkpoint:
            check_space(Path(cfg.output_dir).parent, (cfg.steps+cfg.save_freq-1)//cfg.save_freq-step//cfg.save_freq)
        return original_loaders(cfg, dataset, eval_dataset, step, parallel_dims)

    def prepare(batch, *args, **kwargs):
        ids = batch["index"].reshape(-1).cpu()
        pairs = ids[:2*PAIRS].reshape(PAIRS,2).tolist()
        result = original_process(batch, *args, **kwargs)
        result["v7_target_xy"] = table[ids].to(result["action"].device)
        result["v8_kind"] = [plan.kind(pair) for pair in pairs]
        if dropout:
            dropout.apply(result, ids.numpy())
        return result

    def save(**kwargs):
        folder = Path(kwargs["checkpoint_dir"])
        check_space(Path(kwargs["cfg"].output_dir).parent, 1)
        original_save(**kwargs)
        model = folder/"pretrained_model"
        if json.loads((model/"v7_position.json").read_text())["step"] != kwargs["step"]:
            raise RuntimeError("Position branch and policy step mismatch")
        (model/"v8_relative.json").write_text(json.dumps(dict(settings, step=kwargs["step"]), indent=2))

    train.make_policy = build
    train.make_dataloaders = loaders
    train.EpisodeAwareSampler = partial(PairSampler, plan)
    train._preprocess_dataset_batch = prepare
    train.save_checkpoint = save
    train.main()
    print(f"CUDA peak allocated={torch.cuda.max_memory_allocated()/2**30:.2f} GiB, "
          f"reserved={torch.cuda.max_memory_reserved()/2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
