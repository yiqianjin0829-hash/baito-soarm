"""Run the red/blue SmolVLA policy on the real follower, choosing the colour by keyboard each trial.

Each trial: place both blocks, type r or b (Enter), the policy runs for --seconds with the matching
instruction, then the follower glides back to its start pose. Results are appended to a CSV so the
success rate per colour can be counted afterwards (you type y/n after each trial).

    python rollout_color.py --policy-path ~/lerobot_outputs/train/smolvla_red_blue_v1/checkpoints/last/pretrained_model

Execution is smoothed (SmolVLA chunks are jagged and do not line up with each other):
  * the next chunk is inferred in a background thread while the current one plays (no pause);
  * every chunk is low-pass filtered with a centred moving average (--smooth, ticks). The chunk holds
    future actions, so a centred filter adds no lag;
  * a new chunk is aligned to "now" (actions for ticks that passed during inference are dropped) and
    cross-faded from the old plan over --blend ticks.
--smooth 1 --blend 0 gives the raw policy output. After each trial the jitter analysis of
rollout_jitter.py is printed (roughness, jumps, direction flips).

With --voice the colour is given by a spoken English command instead (see voice_command.py):
press Enter, speak ("grab the red one", "not the blue one" ...), press Enter, then confirm.
"""
import argparse
import csv
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "so101-latency"))
from rollout_jitter import FIELDS, JOINTS, analyze, glide, make_cameras, make_frame  # noqa: E402

from record_color import TASKS  # noqa: E402  same instruction strings as the dataset

RENAME = {"observation.images.top": "observation.images.camera1",
          "observation.images.wrist": "observation.images.camera2"}
FOLLOWER = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79017442-if00"
WRIST = "/dev/v4l/by-id/usb-Innomaker_Innomaker-U20CAM-720P_SN0001-video-index0"
TOP = "/dev/v4l/by-id/usb-046d_HD_Pro_Webcam_C920_6770B85F-video-index0"


def moving_average(x: np.ndarray, k: int) -> np.ndarray:
    """Centred moving average along time, edges padded with the end values."""
    if k <= 1:
        return x
    p = np.pad(x, ((k // 2, k - 1 - k // 2), (0, 0)), mode="edge")
    c = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), p]), axis=0)
    return (c[k:] - c[:-k]) / k


class ChunkPlayer:
    """Plays action chunks at a fixed rate; refills them asynchronously, smoothed and cross-faded."""

    def __init__(self, infer, smooth: int, blend: int, replan: int):
        self.infer, self.smooth, self.blend, self.replan = infer, smooth, blend, replan
        self.lock = threading.Lock()
        self.plan, self.plan_t0, self.tick = None, 0, 0
        self.thread, self.error, self.new_chunk, self.last_infer_ms = None, None, False, 0.0

    def _merge(self, chunk: np.ndarray, obs_tick: int):
        with self.lock:
            now = self.tick
            new = chunk[min(now - obs_tick, len(chunk) - 1):].copy()   # drop actions already in the past
            if self.plan is not None:
                old = self.plan[now - self.plan_t0:]
                k = min(self.blend, len(old), len(new))
                if k:
                    w = (np.arange(1, k + 1) / (k + 1))[:, None]          # weight of the new chunk
                    new[:k] = (1 - w) * old[:k] + w * new[:k]
            self.plan, self.plan_t0, self.new_chunk = new, now, True

    def _work(self, obs, obs_tick):
        try:
            t0 = time.perf_counter()
            chunk = moving_average(self.infer(obs), self.smooth)
            self.last_infer_ms = (time.perf_counter() - t0) * 1000
            self._merge(chunk, obs_tick)
        except Exception as e:  # surfaced in the control loop
            self.error = e

    def start(self, obs):
        """First chunk, synchronously."""
        self._work(obs, 0)
        if self.error:
            raise self.error

    def step(self, obs) -> tuple[np.ndarray, bool, float]:
        """Action for the current tick; kicks off a refill when the plan runs low."""
        if self.error:
            raise self.error
        with self.lock:
            i = self.tick - self.plan_t0
            action = self.plan[min(i, len(self.plan) - 1)]           # hold the last action if starved
            remaining = len(self.plan) - i
            new, self.new_chunk = self.new_chunk, False
            self.tick += 1
        if remaining <= self.replan and (self.thread is None or not self.thread.is_alive()):
            self.thread = threading.Thread(target=self._work, args=(obs, self.tick - 1), daemon=True)
            self.thread.start()
        return action, new, self.last_infer_ms if new else 0.0

    def wait(self):
        if self.thread is not None:
            self.thread.join()


def ask_color() -> str | None:
    while True:
        a = input("\n要搬哪个颜色？ r=红 b=蓝 q=退出，然后回车: ").strip().lower()
        if a in ("q", "quit"):
            return None
        if a in ("r", "red", "红"):
            return "red"
        if a in ("b", "blue", "蓝"):
            return "blue"


def listener_text(listener) -> str:
    return getattr(listener, "last_text", "") if listener else ""


def ask_color_voice(listener) -> str | None:
    while True:
        print("\n--- 说出指令（英语）。不想说话时直接输入 r / b / q 再回车 ---")
        try:
            color, _ = listener.listen()
        except EOFError:
            return None
        a = input(f"识别为 {color or '？'}。回车=确认  r/b=改成红/蓝  s=重说  q=退出: ").strip().lower()
        if a in ("q", "quit"):
            return None
        if a in ("r", "b"):
            return "red" if a == "r" else "blue"
        if a == "" and color:
            return color


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy-path", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=20)
    p.add_argument("--hz", type=float, default=30)
    p.add_argument("--p-coefficient", type=int, default=24)
    p.add_argument("--smooth", type=int, default=7, help="centred moving-average window over each chunk (1 = off)")
    p.add_argument("--blend", type=int, default=15, help="ticks to cross-fade from the old plan to a new chunk (0 = off)")
    p.add_argument("--replan", type=int, default=25,
                   help="start inferring the next chunk when this many planned ticks remain (chunk is 50)")
    p.add_argument("--output", default="results_rollout")
    p.add_argument("--voice", action="store_true", help="choose the colour by spoken English command")
    p.add_argument("--whisper-model", default="small.en")
    p.add_argument("--mic", help="PulseAudio source (pactl list short sources); default = system default")
    args = p.parse_args()

    listener = None
    if args.voice:
        from voice_command import Listener
        listener = Listener(args.whisper_model, mic=args.mic)
    pick = (lambda: ask_color_voice(listener)) if listener else ask_color

    import torch
    from lerobot.common.control_utils import prepare_observation_for_inference
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    device = torch.device("cuda")
    policy = SmolVLAPolicy.from_pretrained(args.policy_path).to(device).eval()
    pre, post = make_pre_post_processors(
        policy.config, pretrained_path=str(args.policy_path),
        preprocessor_overrides={"device_processor": {"device": str(device)},
                                "rename_observations_processor": {"rename_map": RENAME}})
    print(f"policy: {args.policy_path} | chunk {policy.config.chunk_size} | smooth {args.smooth} blend {args.blend} replan {args.replan}")

    def infer_chunk(obs, task):
        with torch.inference_mode():
            batch = pre(prepare_observation_for_inference(make_frame(obs), device, task, "so101_follower"))
            return post(policy.predict_action_chunk(batch)).squeeze(0).float().cpu().numpy()

    robot = SO101Follower(SO101FollowerConfig(port=FOLLOWER, id="so101_follower", use_degrees=True,
                                              position_p_coefficient=args.p_coefficient,
                                              cameras=make_cameras(WRIST, TOP)))
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    summary = out / "color_trials.csv"
    new_file = not summary.exists()
    print("Support the follower: it gets torque on connect and goes limp on exit.")
    robot.connect(calibrate=False)
    try:
        home = robot.get_observation()
        infer_chunk(home, TASKS["red"])  # warm-up
        trial = 0
        while (color := pick()) is not None:
            trial += 1
            task = TASKS[color]
            policy.reset()
            player = ChunkPlayer(lambda o: infer_chunk(o, task), args.smooth, args.blend, args.replan)
            rows, slow, first = [], 0, None
            print(f"运行 {args.seconds:g} 秒：{task}（Ctrl+C 提前结束这一轮）")
            try:
                first = robot.get_observation()
                player.start(first)
                t0 = time.perf_counter()
                while time.perf_counter() - t0 < args.seconds:
                    tick = time.perf_counter()
                    obs = robot.get_observation()
                    o_ms = (time.perf_counter() - tick) * 1000
                    a, new, infer_ms = player.step(obs)
                    s0 = time.perf_counter()
                    robot.send_action({f"{j}.pos": float(v) for j, v in zip(JOINTS, a)})
                    send_ms = (time.perf_counter() - s0) * 1000
                    slow += (time.perf_counter() - tick) > 1.5 / args.hz
                    rows.append([round((tick - t0) * 1000, 1), round(o_ms, 1), round(infer_ms, 1), round(send_ms, 1),
                                 int(new)] + [round(float(v), 2) for v in a]
                                + [round(float(obs[f"{j}.pos"]), 2) for j in JOINTS])
                    time.sleep(max(0.0, tick + 1 / args.hz - time.perf_counter()))
            except KeyboardInterrupt:
                print("\n这一轮提前结束")
            player.wait()
            ok = input("搬对了吗？ y=成功 n=失败 w=搬错颜色: ").strip().lower()[:1] or "?"
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            with (out / f"color-{stamp}-{color}-trial{trial}.csv").open("w", newline="") as fh:
                w = csv.writer(fh); w.writerow(FIELDS); w.writerows(rows)
            analyze(out / f"color-{stamp}-{color}-trial{trial}.csv")
            import cv2  # start view, to check afterwards where the blocks were
            if first is not None: cv2.imwrite(str(out / f"color-{stamp}-{color}-trial{trial}.jpg"), cv2.cvtColor(first["top"], cv2.COLOR_RGB2BGR))
            with summary.open("a", newline="") as fh:
                w = csv.writer(fh)
                if new_file:
                    w.writerow(["time", "policy", "color", "result", "ticks", "slow_ticks", "smooth", "blend", "replan", "voice_text"]); new_file = False
                w.writerow([stamp, args.policy_path, color, ok, len(rows), slow, args.smooth, args.blend, args.replan, listener_text(listener)])
            print("回到起始姿势 ...")
            glide(robot, home)
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
