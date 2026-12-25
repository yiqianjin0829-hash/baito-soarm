"""lerobot-train with smolvla_patch applied (top-camera crop, optionally vision-encoder-only unfreezing).

    python train_patched.py [--crop x,y,w,h | --no-crop] [--vision-only] <usual lerobot-train arguments>

For --vision-only also pass --policy.train_expert_only=false --policy.freeze_vision_encoder=false
(the patch then re-freezes the language model).
"""
import sys

import smolvla_patch


def run():
    args, crop, vision_only = [], smolvla_patch.DEFAULT_CROP, False
    for a in sys.argv[1:]:
        if a == "--no-crop":
            crop = None
        elif a.startswith("--crop="):
            crop = tuple(int(v) for v in a.split("=", 1)[1].split(","))
        elif a == "--vision-only":
            vision_only = True
        else:
            args.append(a)
    out = next((a.split("=", 1)[1] for a in args if a.startswith("--output_dir=")), None)
    smolvla_patch.apply(crop=crop, vision_only=vision_only)
    from lerobot.scripts.lerobot_train import main
    if out:
        smolvla_patch.save(out, crop=crop, vision_only=vision_only)
    print(f"train_patched: crop={crop} vision_only={vision_only}", flush=True)

    sys.argv = ["lerobot-train"] + args
    main()


if __name__ == "__main__":
    run()
