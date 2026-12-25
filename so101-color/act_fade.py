"""SO-101 ACT V2: attenuate the other block independently in two RGB camera views."""
import time
from contextlib import ExitStack

import cv2
import numpy as np

CAMERAS = ("top", "wrist")
# Same 640x480 C920 setup as the V5 recordings. Include both pickup zones and the roll.
TOP_ROI = (160, 175, 440, 430)
DEFAULT_FADE = 1.0
ENSEMBLE = 0.01


def masks(image, camera):
    if camera not in CAMERAS or image.shape != (480, 640, 3) or image.dtype != np.uint8:
        raise ValueError(f"ACT 需要 640×480 RGB 图像，收到 {camera} {image.shape} {image.dtype}")
    x, y, right, bottom = TOP_ROI if camera == "top" else (0, 0, 640, 480)
    hsv = cv2.cvtColor(image[y:bottom, x:right], cv2.COLOR_RGB2HSV)
    red = cv2.bitwise_or(cv2.inRange(hsv, (0, 113, 46), (9, 255, 255)),
                         cv2.inRange(hsv, (171, 113, 46), (179, 255, 255)))
    blue = cv2.inRange(hsv, (99, 93, 29), (139, 255, 255))
    return x, y, {"red": red, "blue": blue}


def components(mask, camera):
    n, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    matches = []
    for i in range(1, n):
        x, y, w, h, area = map(int, stats[i])
        if camera == "top":
            if not (250 <= area <= 2300 and 12 <= w <= 65 and 12 <= h <= 65):
                continue
            # The tape lining and the robot can both produce blue flecks. On the
            # left only accept a block-sized patch inside the roll, never its rim.
            cx, cy = centers[i] + TOP_ROI[:2]
            if cx < 225 and (area < 550 or (cx - 196)**2 + (cy - 344)**2 > 24**2):
                continue
        elif area < 800:
            continue
        matches.append((area, i, x, y, w, h))
    return labels, sorted(matches, reverse=True)


def check_target(image, target):
    """Only check before starting. Occlusion by the gripper is normal during motion."""
    x0, _, colors = masks(image, "top")
    _, matches = components(colors[target], "top")
    if len(matches) != 1:
        return f"顶视图识别到 {len(matches)} 个 {target} 目标，请检查摆放和光线。"
    _, _, x, _, w, _ = matches[0]
    if x0 + x + w/2 < 225:
        return "目标位于胶带圈一侧，请先将目标放回抓取区。"
    return None


def fade_view(image, camera, target, strength=DEFAULT_FADE):
    """Blend the largest non-target component toward its local background; never edit raw input."""
    if target not in ("red", "blue") or not 0 <= strength <= 1:
        raise ValueError("目标只支持 red/blue，淡化强度应在 0 到 1 之间")
    x0, y0, colors = masks(image, camera)
    other = colors["blue" if target == "red" else "red"]
    labels, matches = components(other, camera)
    result = image.copy()
    if not matches or not strength:
        return result
    _, index, x, y, w, h = matches[0]
    # Limit morphology to a patch. The apparent block is much larger at the wrist.
    radius = 5 if camera == "top" else 10
    margin = radius * 3
    left, up = max(0, x-margin), max(0, y-margin)
    roi = np.s_[up:y+h+margin, left:x+w+margin]
    core = (labels[roi] == index).astype(np.uint8) * 255
    patch = result[y0+up:y0+up+core.shape[0], x0+left:x0+left+core.shape[1]]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
    area = cv2.dilate(core, kernel)
    protected = cv2.dilate(colors[target][roi], np.ones((5, 5), np.uint8))
    ring = (cv2.dilate(area, kernel) != 0) & (area == 0) & (other[roi] == 0) & (protected == 0)
    if not ring.any():
        return result
    background = np.median(patch[ring], axis=0).astype(np.float32)
    alpha = cv2.GaussianBlur(area, (0, 0), radius/2).astype(np.float32) * (strength/255)
    if strength == 1.0:
        # Fully replace the block and its edge. Feather only outside the expanded mask.
        alpha[area > 0] = 1
        alpha[protected > 0] = 0
        # The two HSV masks are disjoint, even if the blocks touch.
        alpha[core > 0] = 1
    else:
        alpha[core > 0] = strength
        alpha[protected > 0] = 0
    patch[:] = np.rint(patch + (background - patch) * alpha[:, :, None]).clip(0, 255).astype(np.uint8)
    return result


def fade_pair(obs, target, strength=DEFAULT_FADE):
    return {cam: fade_view(obs[cam], cam, target, strength) for cam in CAMERAS}


class ActPlayer:
    """Use native ACT temporal ensembling at every tick, without SmolVLA chunk blending."""

    def __init__(self, path, strength, joints):
        import torch
        from lerobot.policies.act.configuration_act import ACTConfig
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors

        cv2.setNumThreads(1)
        self.strength, self.joints = strength, joints
        self.target = None
        cfg = ACTConfig.from_pretrained(str(path))
        cfg.device = "cuda"
        cfg.pretrained_backbone_weights = None
        cfg.temporal_ensemble_coeff = ENSEMBLE
        cfg.n_action_steps = 1
        if set(cfg.image_features) != {"observation.images." + cam for cam in CAMERAS}:
            raise ValueError("ACT 检查点必须同时使用 top 和 wrist")
        self.policy = ACTPolicy.from_pretrained(str(path), config=cfg).to(cfg.device).eval()
        self.pre, self.post = make_pre_post_processors(
            cfg, pretrained_path=str(path),
            preprocessor_overrides={"device_processor": {"device": cfg.device}},
            postprocessor_overrides={"device_processor": {"device": "cpu"}})
        print(f"ACT {path} | 双路淡化 {strength:.0%} | temporal ensemble {ENSEMBLE}")

    def inputs(self, obs, target):
        import torch
        # The single-block control sends both raw views directly to ACT.
        images = (fade_pair(obs, target, self.strength) if self.strength
                  else {cam: obs[cam] for cam in CAMERAS})
        batch = {"observation.images." + k: torch.from_numpy(im).permute(2, 0, 1)[None].float()/255
                 for k, im in images.items()}
        batch["observation.state"] = torch.tensor([[obs[j + ".pos"] for j in self.joints]], dtype=torch.float32)
        return self.pre(batch)

    def start(self, obs):
        self.policy.reset()

    def step(self, obs):
        import torch
        start = time.perf_counter()
        with torch.inference_mode():
            action = self.post(self.policy.select_action(self.inputs(obs, self.target)))[0].cpu().numpy()
        if action.shape != (6,) or not np.isfinite(action).all():
            raise ValueError("ACT 动作值异常，已停止")
        return action, True, (time.perf_counter() - start) * 1000

    def wait(self):
        pass  # Synchronous inference, no outstanding action chunk.


def preview_pair(camera_configs, strength, replay=None):
    """Camera-only or recorded video viewer. No robot or serial connection."""
    from tkinter import Tk, Label
    from PIL import Image, ImageTk

    with ExitStack() as stack:
        if replay:
            cap = cv2.VideoCapture(str(replay))
            stack.callback(cap.release)
            if not cap.isOpened():
                raise ValueError(f"无法打开视频 {replay}")

            def read():
                ok, frame = cap.read()
                if not ok:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
                if not ok or frame.shape != (480, 1280, 3):
                    raise ValueError("需要本项目保存的 1280×480 双路录像")
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                return {"top": rgb[:, :640], "wrist": rgb[:, 640:]}
        else:
            from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
            cameras = {}
            for name in CAMERAS:
                cam = OpenCVCamera(camera_configs[name])
                cam.connect()
                stack.callback(cam.disconnect)
                cameras[name] = cam

            def read():
                return {name: cam.async_read() for name, cam in cameras.items()}

        window = Tk()
        window.title("ACT · 双摄像头预览 · 不连接机械臂")
        stack.callback(window.destroy)
        label = Label(window)
        label.pack()
        view = Label(window)
        view.pack()
        target = "red"
        closed = False

        def key(event=None):
            nonlocal target, closed
            name = event.keysym.lower() if event else "q"
            if name in ("q", "escape"):
                closed = True
            if name in ("r", "b"):
                target = "red" if name == "r" else "blue"

        window.bind("<Key>", key)
        window.protocol("WM_DELETE_WINDOW", key)
        while not closed:
            t = time.monotonic()
            obs = read()
            filtered = fade_pair(obs, target, strength)
            grid = np.vstack([np.hstack([pair[c] for c in CAMERAS]) for pair in (obs, filtered)])
            view.image = ImageTk.PhotoImage(Image.fromarray(cv2.resize(grid, (960, 720))))
            view.configure(image=view.image)
            label.configure(text=f"左 顶视 · 右 腕部     上 原图 · 下 ACT 输入     保留 {target}，淡化 {strength:.0%}     R 红 / B 蓝 / Q 退出")
            window.update()
            time.sleep(max(0, 1/30 - (time.monotonic() - t)))
