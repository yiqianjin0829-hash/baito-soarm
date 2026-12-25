"""Run a trained ACT policy on the SO-101 follower for repeated trials and measure jitter.

Each trial waits for Enter, runs the policy for --seconds, then glides the follower back to the pose
it had at start-up and waits again. Every control tick is logged (timestamps, inference time, whether
a new action chunk was predicted, commanded action, follower position) to a CSV, and a jitter summary
is printed after each trial.

Examples (Windows, lerobot env):
    python rollout_jitter.py --policy-path <...>\\checkpoints\\025000\\pretrained_model
    python rollout_jitter.py --policy-path <...> --n-action-steps 30        # re-plan every 1 s
    python rollout_jitter.py --policy-path <...> --temporal-ensemble 0.01   # re-plan every tick, blended
    python rollout_jitter.py --analyze results_rollout\\rollout-....csv     # re-analyze a saved run
"""
import argparse
import csv
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def make_cameras(wrist="1", top="2"):
    """Same camera settings as the recording: MJPG, 640x480 at 30 fps, wrist rotated 180.
    Windows uses DirectShow; Linux uses OpenCV's default (V4L2). A camera is an index ("1") or a path
    ("/dev/v4l/by-id/...-video-index0")."""
    from lerobot.cameras.configs import Cv2Backends, Cv2Rotation
    from lerobot.cameras.opencv import OpenCVCameraConfig

    common = dict(width=640, height=480, fps=30, fourcc="MJPG")
    if sys.platform == "win32":
        common["backend"] = Cv2Backends.DSHOW
    pick = lambda c: int(c) if str(c).isdigit() else Path(c)
    return {"wrist": OpenCVCameraConfig(index_or_path=pick(wrist), rotation=Cv2Rotation.ROTATE_180, **common),
            "top": OpenCVCameraConfig(index_or_path=pick(top), **common)}
FIELDS = (["t_ms", "obs_ms", "infer_ms", "send_ms", "new_chunk"]
          + [f"{j}.action" for j in JOINTS] + [f"{j}.state" for j in JOINTS])


# ----------------------------------------------------------------------------------------------- analysis
def analyze(path):
    with open(path, newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) < 10:
        print("Too few ticks to analyze."); return
    t = np.array([float(r["t_ms"]) for r in rows])
    inf = np.array([float(r["infer_ms"]) for r in rows])
    new = np.array([r["new_chunk"] == "1" for r in rows])
    act = np.array([[float(r[f"{j}.action"]) for j in JOINTS] for r in rows])
    st = np.array([[float(r[f"{j}.state"]) for j in JOINTS] for r in rows])
    period = np.diff(t)
    print(f"\n=== {Path(path).name}: {len(rows)} ticks over {t[-1] / 1000:.1f} s ===")
    print(f"loop: {1000 / period.mean():.1f} Hz | period p50 {np.median(period):.1f} p95 {np.percentile(period, 95):.1f}"
          f" max {period.max():.1f} ms | ticks over 50 ms: {(period > 50).sum()}")
    if new.any():
        print(f"inference: new-chunk ticks {new.sum()} (median {np.median(inf[new]):.1f} ms, max {inf[new].max():.1f} ms)"
              f" | other ticks median {np.median(inf[~new]) if (~new).any() else 0:.2f} ms")
    arm = slice(0, 5)
    da = np.abs(np.diff(act[:, arm], axis=0))           # command step per tick, deg
    ds = np.abs(np.diff(st[:, arm], axis=0))
    boundary = new[1:]                                   # step i->i+1 starts with a new chunk at i+1
    moving = np.median(da, axis=0)
    print("\ncommand step per tick (deg) J1..J5:")
    print("  median, all ticks      ", np.round(np.median(da, axis=0), 2))
    if boundary.any() and (~boundary).any():
        print("  median, chunk switches ", np.round(np.median(da[boundary], axis=0), 2))
        print("  max,    chunk switches ", np.round(da[boundary].max(axis=0), 2))
        print("  max,    other ticks    ", np.round(da[~boundary].max(axis=0), 2))
    # jumps: a command step far above that joint's typical step
    thresh = np.maximum(2.0, 4 * moving)
    jumps = np.argwhere(da > thresh)
    at_switch = sum(bool(boundary[i]) for i, _ in jumps) if len(jumps) else 0
    print(f"\ncommand jumps (> max(2 deg, 4x typical step)): {len(jumps)}"
          + (f", {at_switch} of them at a chunk switch" if len(jumps) else ""))
    for i, j in sorted(jumps.tolist(), key=lambda ij: -da[ij[0], ij[1]])[:6]:
        print(f"  t={t[i + 1] / 1000:5.2f}s {JOINTS[j]:<14} {da[i, j]:5.1f} deg"
              + ("  <- new chunk" if boundary[i] else ""))
    # roughness: RMS of the second difference (deg per tick^2); higher = shakier
    rough_a = np.sqrt(np.mean(np.diff(act[:, arm], 2, axis=0) ** 2, axis=0))
    rough_s = np.sqrt(np.mean(np.diff(st[:, arm], 2, axis=0) ** 2, axis=0))
    print("\nroughness (RMS 2nd difference, deg) J1..J5:")
    print("  command  ", np.round(rough_a, 2))
    print("  follower ", np.round(rough_s, 2))
    # direction flips of the follower while its command keeps moving one way
    va, vs = np.diff(act[:, arm], axis=0), np.diff(st[:, arm], axis=0)
    flips = []
    for j in range(5):
        steady = (np.abs(va[1:, j]) > 0.3) & (np.sign(va[1:, j]) == np.sign(va[:-1, j]))
        flip = steady & (np.sign(vs[1:, j]) != np.sign(vs[:-1, j])) & (np.abs(vs[1:, j]) > 0.3)
        flips.append(int(flip.sum()))
    print(f"follower direction flips while command moves steadily J1..J5: {flips}")
    print(f"saved: {path}")


# ----------------------------------------------------------------------------------------------- running
def glide(robot, target, seconds=2.0, hz=30, *, start=None):
    """Move the follower smoothly from its current pose to `target` (dict of joint.pos)."""
    if start is None:
        start = robot.get_observation()
    cur = np.array([start[f"{j}.pos"] for j in JOINTS])
    goal = np.array([target[f"{j}.pos"] for j in JOINTS])
    steps = max(1, int(seconds * hz))
    for k in range(1, steps + 1):
        s = 0.5 - 0.5 * np.cos(np.pi * k / steps)       # smooth start and stop
        robot.send_action({f"{j}.pos": float(v) for j, v in zip(JOINTS, cur + s * (goal - cur))})
        time.sleep(1 / hz)


def make_frame(obs):
    frame = {"observation.state": np.array([obs[f"{j}.pos"] for j in JOINTS], dtype=np.float32)}
    for cam in ("wrist", "top"):
        frame[f"observation.images.{cam}"] = obs[cam]
    return frame


def run(args):
    import torch
    from lerobot.common.control_utils import predict_action
    from lerobot.policies.act.modeling_act import ACTPolicy, ACTTemporalEnsembler
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = ACTPolicy.from_pretrained(args.policy_path).to(device).eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(args.policy_path))
    if args.temporal_ensemble is not None:
        policy.config.temporal_ensemble_coeff = args.temporal_ensemble
        policy.config.n_action_steps = 1
        policy.temporal_ensembler = ACTTemporalEnsembler(args.temporal_ensemble, policy.config.chunk_size)
    elif args.n_action_steps:
        policy.config.n_action_steps = args.n_action_steps
    policy.reset()
    mode = (f"temporal ensemble {args.temporal_ensemble}" if args.temporal_ensemble is not None
            else f"re-plan every {policy.config.n_action_steps} ticks ({policy.config.n_action_steps / args.hz:.2f} s)")
    print(f"policy: {args.policy_path}\nmode: {mode} | chunk_size {policy.config.chunk_size} | device {device}")

    robot = SO101Follower(SO101FollowerConfig(port=args.follower_port, id="so101_follower", use_degrees=True,
                                              position_p_coefficient=args.p_coefficient,
                                              cameras=make_cameras(args.wrist_cam, args.top_cam)))
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    print("Support the follower: it gets torque on connect and goes limp on exit.")
    robot.connect(calibrate=False)
    try:
        home = robot.get_observation()
        # warm up CUDA so the first real tick is not a 300 ms stall
        predict_action(make_frame(home), policy, device, pre, post, False, args.task, "so101_follower")
        trial = 0
        while True:
            answer = input(f"\nTrial {trial + 1}: place the block, then press Enter to run (q + Enter to quit): ")
            if answer.strip().lower().startswith("q"):
                break
            policy.reset()
            rows, t0 = [], time.perf_counter()
            stamp = lambda: (time.perf_counter() - t0) * 1000
            print(f"running {args.seconds:g} s ... (Ctrl+C ends this trial early)")
            try:
                while time.perf_counter() - t0 < args.seconds:
                    tick = time.perf_counter()
                    t_ms = stamp()
                    obs = robot.get_observation(); obs_ms = stamp() - t_ms
                    new_chunk = args.temporal_ensemble is not None or len(policy._action_queue) == 0
                    a0 = stamp()
                    action = predict_action(make_frame(obs), policy, device, pre, post, False, args.task, "so101_follower")
                    infer_ms = stamp() - a0
                    a = action.squeeze(0).cpu().numpy() if hasattr(action, "cpu") else np.asarray(action).squeeze()
                    s0 = stamp()
                    robot.send_action({f"{j}.pos": float(v) for j, v in zip(JOINTS, a)})
                    send_ms = stamp() - s0
                    rows.append([round(t_ms, 2), round(obs_ms, 2), round(infer_ms, 2), round(send_ms, 2), int(new_chunk)]
                                + [round(float(v), 3) for v in a] + [round(float(obs[f"{j}.pos"]), 3) for j in JOINTS])
                    time.sleep(max(0.0, tick + 1 / args.hz - time.perf_counter()))
            except KeyboardInterrupt:
                print("\ntrial stopped early")
            trial += 1
            tag = f"te{args.temporal_ensemble}" if args.temporal_ensemble is not None else f"n{policy.config.n_action_steps}"
            tag = f"p{args.p_coefficient}-{tag}"
            path = out / datetime.now().strftime(f"rollout-%Y%m%d-%H%M%S-{tag}-trial{trial}.csv")
            with path.open("w", newline="") as fh:
                w = csv.writer(fh); w.writerow(FIELDS); w.writerows(rows)
            print("returning to the start pose ...")
            glide(robot, home)
            analyze(path)
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        robot.disconnect()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy-path", type=Path)
    p.add_argument("--follower-port", default="COM4", help="COM4 on Windows; /dev/serial/by-id/... on Linux")
    p.add_argument("--wrist-cam", default="1", help="camera index or device path (rotated 180)")
    p.add_argument("--top-cam", default="2", help="camera index or device path")
    p.add_argument("--p-coefficient", type=int, default=24, help="must match the P used while recording")
    p.add_argument("--task", default="Put the blue block into the tape roll")
    p.add_argument("--seconds", type=float, default=20)
    p.add_argument("--hz", type=float, default=30)
    p.add_argument("--n-action-steps", type=int, help="Ticks executed per prediction (ACT default 100)")
    p.add_argument("--temporal-ensemble", type=float, help="Re-plan every tick and blend chunks (e.g. 0.01)")
    p.add_argument("--output", default="results_rollout")
    p.add_argument("--analyze", type=Path, help="Only analyze a saved rollout CSV")
    args = p.parse_args()
    if args.analyze:
        analyze(args.analyze); return
    if not args.policy_path:
        p.error("--policy-path is required")
    run(args)


if __name__ == "__main__":
    code = 0
    try:
        main()
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    except BaseException:
        import traceback
        traceback.print_exc()
        code = 1
    finally:
        sys.stdout.flush(); sys.stderr.flush()
        # DirectShow camera threads can keep the process alive (and the camera locked) after an error.
        os._exit(code)
