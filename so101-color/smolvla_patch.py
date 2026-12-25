"""Two changes to SmolVLA that LeRobot 0.7.0 has no flags for. Training, rollout and the offline checks must
apply the same patch, so it lives here.

1. Crop the top camera (camera1) to the table before SmolVLA resizes it to 512x512. SmolVLA compresses
   each image to 64 visual tokens; in the full 640x480 view a block is ~20 px, so after the crop it is
   about twice as large in the model input.
2. Train the vision encoder (and connector) but keep the language model frozen ("vision only").
   With train_expert_only=True LeRobot freezes the whole VLM, vision included; with False it unfreezes
   the language model too (v3: did not help). arXiv 2612.05650 (Table 2) reports vision-unfrozen as the
   best SmolVLA variant (69% vs 42% expert-only on PushT), language-model-unfrozen no better (38%).

The settings are written next to the run, <output_dir>_smolvla_patch.json, by train_patched.py (lerobot-train
refuses an existing output_dir); load_for(policy_path) finds it from a checkpoint path and applies the crop.
"""
import json
from pathlib import Path

CROP_KEY = "observation.images.camera1"
DEFAULT_CROP = (110, 110, 320, 320)  # x, y, w, h in the 640x480 top image


def apply(crop=DEFAULT_CROP, vision_only=False):
    from lerobot.policies.smolvla import modeling_smolvla, smolvlm_with_expert

    # check_language can load cropped and full-frame checkpoints in either order.
    policy = modeling_smolvla.SmolVLAPolicy
    orig = getattr(policy.prepare_images, "_uncropped", policy.prepare_images)
    if crop:
        x, y, w, h = crop
        reported = False

        def prepare_images(self, batch):
            nonlocal reported
            img = batch[CROP_KEY]
            if min(x, y) < 0 or min(w, h) <= 0 or x + w > img.shape[-1] or y + h > img.shape[-2]:
                raise ValueError(f"Invalid crop {crop} for {CROP_KEY} shape {tuple(img.shape)}")
            batch = dict(batch)
            batch[CROP_KEY] = img[..., y:y + h, x:x + w]
            if not reported:
                print(f"smolvla_patch: {CROP_KEY} {tuple(img.shape)} -> {tuple(batch[CROP_KEY].shape)} "
                      f"at ({x}, {y})", flush=True)
                reported = True
            return orig(self, batch)

        prepare_images._uncropped = orig
        policy.prepare_images = prepare_images
    else:
        policy.prepare_images = orig

    if vision_only:
        M = smolvlm_with_expert.SmolVLMWithExpertModel
        orig_grad, orig_train = M.set_requires_grad, M.train

        def set_requires_grad(self):
            orig_grad(self)                       # called with train_expert_only=False: whole VLM trainable
            vlm = self.get_vlm_model()
            for name, p in self.vlm.named_parameters():
                p.requires_grad = False
            for p in vlm.vision_model.parameters():
                p.requires_grad = True
            for p in vlm.connector.parameters():
                p.requires_grad = True

        def train(self, mode=True):
            out = orig_train(self, mode)
            if mode:
                self.vlm.eval()                   # frozen language model: no dropout
                self.get_vlm_model().vision_model.train()
                self.get_vlm_model().connector.train()
            return out

        M.set_requires_grad, M.train = set_requires_grad, train


def _file(run_dir):
    run_dir = Path(run_dir)
    return run_dir.parent / f"{run_dir.name}_smolvla_patch.json"


def save(output_dir, crop=DEFAULT_CROP, vision_only=False):
    _file(output_dir).write_text(json.dumps({"crop": crop, "vision_only": vision_only}))


def load_for(policy_path):
    """Apply the crop recorded next to a training run (if any). Returns the settings or None."""
    for d in Path(policy_path).expanduser().resolve().parents:
        f = _file(d)
        if f.exists():
            cfg = json.loads(f.read_text())
            apply(crop=tuple(cfg["crop"]) if cfg.get("crop") else None, vision_only=False)
            print(f"smolvla_patch: crop {cfg.get('crop')} (from {f})")
            return cfg
    apply(crop=None)
    return None
