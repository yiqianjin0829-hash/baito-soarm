"""Run SmolVLA or the dual-view filtered ACT policy on the real follower.

Each trial: place both blocks, type r or b (Enter), the policy runs for up to --seconds with the matching
instruction, then the follower glides back to its start pose. Results are appended to a CSV so the
success rate per colour can be counted afterwards (you type y/n after each trial).

    bash rollout_v3.sh --home-only   # follower only, no policy or cameras
    bash rollout_v3.sh               # align to demo home, then run v3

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

RENAME = {"observation.images.top": "observation.images.camera1",
          "observation.images.wrist": "observation.images.camera2"}
FOLLOWER = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79017442-if00"
WRIST = "/dev/v4l/by-id/usb-Innomaker_Innomaker-U20CAM-720P_SN0001-video-index0"
TOP = "/dev/v4l/by-id/usb-046d_HD_Pro_Webcam_C920_6770B85F-video-index0"

# local/red_blue_into_tape_20261216_201938, episode 62 frame 0. Its measured
# observation.state is nearest to the componentwise median of the 80 starts.
# First five joints in degrees, gripper in LeRobot's 0..100 units.
DEMO_HOME = dict(zip((f"{j}.pos" for j in JOINTS),
                     (-12.967, -102.022, 91.209, 63.648, -2.418, 0.206), strict=True))
# V5 trimmed episode 10, frame 0. Closest measured start to the 48-episode median.
V5_HOME = dict(zip((f"{j}.pos" for j in JOINTS),
                   (-7.692, -102.110, 90.681, 66.198, -0.308, 0.206), strict=True))
# V7 mixed episode 33, frame 0. Nearest start to the median of the 48 full demos.
V7_HOME = dict(zip((f"{j}.pos" for j in JOINTS),
                   (-4.967, -102.110, 88.923, 72.703, 0.308, 0.275), strict=True))
# The 90th percentile of |elbow_flex - demo home| over the 80 starts is 2.38°.
HOME_TOLERANCE = np.array([2, 1, 2.5, 2, 2, 3])


class HomeError(RuntimeError):
    """The follower is not ready to start a trial."""


class V5Release:
    """Stop after one pick and release on the fixed V5 table. Use measured joints, not predictions."""

    RELEASED = "检测到胶带圈处松爪"

    def __init__(self, pickup_pan_limit=5):
        self.pickup_pan_limit = pickup_pan_limit
        self.opened = False
        self.closed = False
        self.at_roll = False
        self.release_frames = 0

    def update(self, obs):
        pan, grip = obs["shoulder_pan.pos"], obs["gripper.pos"]
        # ACT demos include pickup at +9 degrees. Ignore the closed gripper at home.
        if pan < self.pickup_pan_limit and grip >= 18:
            self.opened = True
        if self.opened and pan < self.pickup_pan_limit and grip <= 14:
            self.closed = True
        # V5 demos release around +22 degrees; a held block measures about 13.
        if self.closed and pan >= 15:
            self.at_roll = True
        if self.at_roll:
            self.release_frames = self.release_frames + 1 if grip >= 15 else 0
            if self.release_frames >= 3:
                return self.RELEASED
            if pan < 12:
                return "已离开放置区，未确认松爪，请检查夹爪"
        return None


def home_error(obs, home):
    return np.array([obs[f"{j}.pos"] - home[f"{j}.pos"] for j in JOINTS])


def check_home(obs, home):
    err = home_error(obs, home)
    print("回位误差（实测减目标）", "  ".join(f"{j} {e:+.2f}" for j, e in zip(JOINTS, err)))
    failed = np.flatnonzero(~(np.abs(err) <= HOME_TOLERANCE))
    if failed.size:
        details = "，".join(f"{JOINTS[i]} {err[i]:+.3f}（允许 ±{HOME_TOLERANCE[i]:g}）" for i in failed)
        raise HomeError(f"起始姿态超差，{details}。未启动策略，请检查夹爪、关节阻挡和校准。")


def return_home(robot, home, *, initial=False):
    if initial:
        # Re-read after Enter. Use the same pose for timing and interpolation.
        start = robot.get_observation()
        distance = np.abs(home_error(start, home))
        if not np.isfinite(distance).all():
            raise HomeError("关节读数无效，未发送回位指令。")
        # Stretch the original two-second glide for longer moves.
        seconds = max(2.0, distance[:5].max() / 10, distance[5] / 15)
        print(f"开始回位，预计 {seconds:.1f} 秒。", flush=True)
        glide(robot, home, seconds=seconds, start=start)
    else:
        glide(robot, home)
    time.sleep(0.5)  # let the motors settle and both cameras refresh
    obs = robot.get_observation()
    check_home(obs, home)
    return obs


def return_after_release(robot, home, reason):
    """Only the normal V5 release event may start an unattended return."""
    if reason != V5Release.RELEASED:
        return False
    # Let the last open command settle, then recheck before moving away.
    time.sleep(0.2)
    obs = robot.get_observation()
    if not (obs["gripper.pos"] >= 15 and obs["shoulder_pan.pos"] >= 15):
        print("未能复核放置区松爪状态，暂停自动回位。")
        return False
    print("松爪完成，正在自动回到示教起点，请保持工作区清空。", flush=True)
    return_home(robot, home)
    print("已回到示教起点，姿态检查通过。", flush=True)
    return True


def prepare_home(robot, home=DEMO_HOME):
    if not robot.is_calibrated:
        raise HomeError("从臂校准与本地文件不匹配，未发送回位指令。")
    obs = robot.get_observation()
    print("关节                当前     示教目标   （前五轴为度，夹爪为 0–100）")
    for key, target in home.items():
        print(f"{key[:-4]:16} {obs[key]:8.2f} {target:10.2f}")
    if input("确认夹爪空置、回位路径和工作区已清空，按回车缓慢回位，其他输入断扭退出 ").strip():
        return None
    return return_home(robot, home, initial=True)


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


def save_video(path, frames, hz):
    """Encode after motion. Frame i corresponds to trajectory row i (excluding the header)."""
    from fractions import Fraction
    import av

    temp = path.with_suffix(".partial.mp4")
    try:
        with av.open(str(temp), "w") as container:
            stream = container.add_stream("libx264", rate=Fraction(str(hz)))
            stream.height, stream.width = frames[0].shape[:2]
            stream.pix_fmt = "yuv420p"
            stream.options = {"preset": "ultrafast", "crf": "18"}
            for rgb in frames:
                frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        temp.replace(path)
        print(f"已保存双相机录像 {path}（{len(frames)} 帧，左俯视、右腕部）")
    finally:
        temp.unlink(missing_ok=True)


def ask_color_voice(listener) -> str | None:
    while True:
        print("\n请用英语指定一个颜色，例如 Pick the red block。")
        try:
            color, _ = listener.listen()
        except EOFError:
            return None
        while True:
            prompt = (f"目标 {color}，确认手已离开且路径清空，回车开始" if color
                      else "未识别唯一目标，回车重说")
            a = input(prompt + "，r/b 改颜色，s 重说，q 退出 ").strip().lower()
            if a in ("q", "quit"):
                return None
            if a == "s" or (not a and not color):
                break
            if a in ("r", "b"):
                color = "red" if a == "r" else "blue"
            elif not a and color:
                return color


def act_pick(listener):
    """ACT uses the terminal for placement and keeps both cameras for inference."""
    if listener is None:
        return ask_color()
    while True:
        try:
            answer = input("摆好方块，手离开工作区后回车开始听音，q 退出 ").strip().lower()
            if answer in ("q", "quit"):
                return None
            if answer:
                continue
            color, _ = listener.listen_once()
        except EOFError:
            return None
        except (OSError, RuntimeError) as exc:
            print(f"语音输入失败，未启动策略。{exc}")
            return None
        if color in ("red", "blue"):
            return color
        print("未听清单个目标，未执行。")


def v5_voice_pick(robot, listener, *, free_placement=False):
    """Listen for one command after placement. Never reuse a previous utterance."""
    from position_test import preview
    from v5_guide import POINTS

    row = {} if free_placement else {p + "点" + axis: value for p, xy in POINTS.items() for axis, value in zip("xy", xy)}
    heading = "在示教范围内自由摆放红蓝两块，保持胶带圈不动" if free_placement else "红蓝各一块，任意交换位置"
    while preview(robot, row, heading=heading, circles_only=True,
                  hint="手离开工作区后再下指令。收到指令即执行。关窗退出。",
                  done_text="开始听指令（空格）" if listener else "回终端选色（空格）"):
        if listener is None:
            return ask_color()
        try:
            color, _ = listener.listen_once()
        except (OSError, RuntimeError) as exc:
            print(f"语音输入失败，未启动策略。{exc}")
            return None
        if color in ("red", "blue"):
            return color
        heading = "未听清单个目标，未执行。请重新说一句英文指令"
    return None


def load_policy(args):
    import torch
    from lerobot.common.control_utils import prepare_observation_for_inference
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    import smolvla_patch
    patch = smolvla_patch.load_for(args.policy_path)
    if args.position_test:
        crop = tuple((patch or {}).get("crop") or ())
        expected = () if args.position_view == "full" else smolvla_patch.DEFAULT_CROP
        if crop != expected:
            raise ValueError(f"模型俯视裁剪配置与测试不符，预期 {expected}，实际 {crop}")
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

    return policy, infer_chunk


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy-path", type=Path)
    p.add_argument("--home-only", action="store_true", help="only align and check the follower, no cameras or policy")
    p.add_argument("--position-test", action="store_true", help="run the fixed-position red/blue test")
    p.add_argument("--v5-fixed", action="store_true", help="use V5 home and the four fixed A/B trials")
    p.add_argument("--v7", action="store_true", help="V7 free placement with the 48-demo start pose")
    guided = p.add_mutually_exclusive_group()
    guided.add_argument("--pairing-test", action="store_true", help="V7 guided 16-trial pairing comparison")
    guided.add_argument("--holdout-test", action="store_true", help="V7/V8 guided 16-trial held-out layouts")
    p.add_argument("--act-fade", action="store_true", help="ACT V2, filter the other block in both cameras")
    p.add_argument("--fade", type=float, default=None, help="0 = original images, 1 = full background fill")
    p.add_argument("--preview-only", action="store_true", help="ACT or pairing placement preview, no robot")
    p.add_argument("--replay", type=Path, help="preview a recorded top/wrist MP4 without hardware")
    p.add_argument("--position-view", choices=["crop", "full"], default="crop",
                   help="expected top-camera input for the fixed-position test")
    p.add_argument("--record-video", action="store_true", help="save paired top/wrist video for each trial")
    p.add_argument("--plan-only", action="store_true", help="print the test plan without connecting any devices")
    p.add_argument("--no-preview", action="store_true", help="use terminal placement prompts only")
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
    if args.v7 and (args.act_fade or args.v5_fixed or args.position_test):
        p.error("V7 自由摆放不能与其他测试模式同时使用")
    test = None
    guided_test = args.pairing_test or args.holdout_test
    if guided_test:
        if (not args.v7 or not args.policy_path or args.voice or args.no_preview or args.home_only
                or args.replay or args.fade is not None):
            p.error("引导测试需使用 V7 起始姿态、摆放预览与表中指令")
        from pairing_test import PairingTest, describe as describe_pair, preview_only
        test = PairingTest(args.output, args.policy_path, holdout=args.holdout_test)
        if args.plan_only or test.done:
            test.summary()
            for row in test.plan[test.index:]:
                print(describe_pair(row), row["类型"])
            return
        if args.preview_only:
            preview_only(test, make_cameras(WRIST, TOP)["top"])
            return
        if not sys.stdin.isatty():
            p.error("请在交互式终端中启动引导测试")
    if args.act_fade:
        from act_fade import ActPlayer, DEFAULT_FADE, ENSEMBLE, check_target, preview_pair
        args.fade = DEFAULT_FADE if args.fade is None else args.fade
        if not 0 <= args.fade <= 1:
            p.error("--fade 必须在 0 到 1 之间")
        if args.plan_only:
            source = "终端回车开始听音" if args.voice else "键盘 r/b"
            print(f"ACT V2 · 顶视 + 腕部 · 非目标淡化 {args.fade:.0%} · 无摆放预览 · {source} · 松爪后自动回位")
            if args.voice:
                print("麦克风", args.mic or "系统默认")
            return
        if args.preview_only or args.replay:
            preview_pair(None if args.replay else make_cameras(WRIST, TOP), args.fade, args.replay)
            return
        args.v5_fixed = True
    elif args.preview_only or args.replay or args.fade is not None:
        p.error("--preview-only、--replay 和 --fade 仅适用于 --act-fade")
    home = V7_HOME if args.v7 else (V5_HOME if args.v5_fixed else DEMO_HOME)
    single_pick = args.v5_fixed or args.v7
    if args.v5_fixed:
        args.position_test = not (args.voice or args.act_fade)
        args.position_view = "full"
        if args.voice and not args.act_fade and args.no_preview:
            p.error("当前模式需要摆放校正窗口")
    if args.plan_only:
        if args.v7:
            source = "英文语音" if args.voice else "键盘 r/b"
            print(f"{args.policy_path} · 回位 → 自由摆放 → {source} → 最多 {args.seconds:g} 秒 → 确认松爪后自动回位 → 评分")
            return
        if args.v5_fixed and args.voice:
            print("V5 语音模式：回位 → 两个白圈任选红蓝摆法 → 空格开始听音 → 单次搬运 → 松爪后自动回位 → 评分")
            return
        from position_test import describe, read_plan
        for row in read_plan(v5_fixed=args.v5_fixed):
            print(describe(row))
        return
    if args.record_video and not args.home_only:
        # At 640x480 RGB per camera, the default 20 s at 30 Hz uses about 1 GiB per trial.
        if not (args.hz > 0 and 0 < args.seconds * args.hz <= 600):
            p.error("双相机内存录像每轮支持 1 至 600 帧，请调整 --seconds 和 --hz")
        import av
        av.codec.Codec("libx264", "w")  # fail before connecting if the encoder is missing
    if args.position_test and args.voice:
        p.error("固定测试按表指定颜色，不能同时使用 --voice")
    if not args.home_only and not args.policy_path:
        p.error("--policy-path is required for rollout")
    if args.position_test and not args.home_only:
        from position_test import PositionTest
        test = PositionTest(args.output, args.policy_path, not args.no_preview, v5_fixed=args.v5_fixed)
        if test.done:
            print("已完成全部轮次。重测时用 --output 指定新目录。")
            return
    devices = [FOLLOWER] if args.home_only else [FOLLOWER, WRIST, TOP]
    missing = [path for path in devices if not Path(path).exists()]
    if missing:
        p.error("未检测到设备，请检查 USB 连接和设备路径\n" + "\n".join(missing))

    listener = None
    if args.voice and not args.home_only:
        from voice_command import Listener
        print("麦克风", args.mic or "系统默认")
        listener = Listener(args.whisper_model, mic=args.mic)

    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    if not args.home_only:
        from record_color import TASKS
        if args.act_fade:
            act = ActPlayer(args.policy_path, args.fade, JOINTS)
        else:
            policy, infer_chunk = load_policy(args)
        out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
        summary = out / "color_trials.csv"
        new_file = not summary.exists()

    robot = SO101Follower(SO101FollowerConfig(port=FOLLOWER, id="so101_follower", use_degrees=True,
                                              position_p_coefficient=args.p_coefficient,
                                              cameras={} if args.home_only else make_cameras(WRIST, TOP)))
    if guided_test:
        print(describe_pair(test.plan[test.index]))
        if input("尚未连接从臂。请托稳从臂并清空工作区，输入 start 并回车连接上扭矩，其他输入退出 ").strip() != "start":
            return
    print("正在连接从臂并上扭矩，退出时会断扭。", flush=True)
    robot.connect(calibrate=False)
    try:
        aligned = prepare_home(robot, home)
        if aligned is None:
            return
        print("示教起始姿态检查通过。")
        if args.home_only:
            input("仅回位测试已完成。请托住从臂，按回车断扭退出 ")
            return
        if single_pick:
            print("检测到松爪后会自动回位，请等姿态检查通过后再进入工作区。")
        if args.act_fade:
            act.target = "red"
            act.step(aligned)  # Warm-up only. start() resets the temporal ensemble.
        else:
            infer_chunk(aligned, TASKS["red"])
        trial = 0
        while True:
            if test:
                color = test.pick(robot)
            elif args.act_fade or (args.v7 and args.no_preview):
                color = act_pick(listener)
            elif single_pick:
                color = v5_voice_pick(robot, listener, free_placement=args.v7)
            elif listener:
                color = ask_color_voice(listener)
            else:
                color = ask_color()
            if color is None:
                break
            trial = test.index + 1 if test else trial + 1
            task = TASKS[color]
            if args.act_fade:
                act.target = color
                player = act
            else:
                policy.reset()
                player = ChunkPlayer(lambda o: infer_chunk(o, task), args.smooth, args.blend, args.replan)
            rows, slow, first = [], 0, None
            frames = []
            # V7 grasp pan reaches +7 degrees. All 48 full demos close below +10.
            pickup_limit = 10 if args.v7 else (12 if args.act_fade else 5)
            detector = V5Release(pickup_limit) if single_pick else None
            reason = "达到时限"
            print(f"最多运行 {args.seconds:g} 秒：{task}（Ctrl+C 提前结束这一轮）")
            try:
                first = robot.get_observation()
                check_home(first, home)
                if guided_test:
                    from v5_guide import measure
                    message, aligned = measure(first["top"], test.plan[test.index])
                    if not aligned:
                        print(message, "未发送动作，请在预览窗口重新摆放。")
                        continue
                if args.act_fade:
                    issue = check_target(first["top"], color)
                    if issue:
                        print(issue, "未发送动作，重新摆放。")
                        continue
                player.start(first)
                t0 = time.perf_counter()
                while time.perf_counter() - t0 < args.seconds:
                    tick = time.perf_counter()
                    obs = robot.get_observation()
                    o_ms = (time.perf_counter() - tick) * 1000
                    if detector:
                        stop = detector.update(obs)
                        if stop:
                            reason = stop
                            break
                    a, new, infer_ms = player.step(obs)
                    s0 = time.perf_counter()
                    robot.send_action({f"{j}.pos": float(v) for j, v in zip(JOINTS, a)})
                    send_ms = (time.perf_counter() - s0) * 1000
                    if args.record_video:
                        # Snapshot the same observation as the logged state. No codec or file I/O here.
                        frames.append(np.concatenate((obs["top"], obs["wrist"]), axis=1))
                    slow += (time.perf_counter() - tick) > 1.5 / args.hz
                    rows.append([round((tick - t0) * 1000, 1), round(o_ms, 1), round(infer_ms, 1), round(send_ms, 1),
                                 int(new)] + [round(float(v), 2) for v in a]
                                + [round(float(obs[f"{j}.pos"]), 2) for j in JOINTS])
                    time.sleep(max(0.0, tick + 1 / args.hz - time.perf_counter()))
            except KeyboardInterrupt:
                reason = "手动结束"
            player.wait()
            print(f"本轮停止，{reason}，共发送 {len(rows)} 帧")
            if not rows:
                print("本轮没有执行动作，未记入结果。")
                continue
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            returned = single_pick and return_after_release(robot, home, reason)
            with (out / f"color-{stamp}-{color}-trial{trial}.csv").open("w", newline="") as fh:
                w = csv.writer(fh); w.writerow(FIELDS); w.writerows(rows)
            import cv2  # start view, to check afterwards where the blocks were
            if first is not None: cv2.imwrite(str(out / f"color-{stamp}-{color}-trial{trial}.jpg"), cv2.cvtColor(first["top"], cv2.COLOR_RGB2BGR))
            if test or single_pick:
                cv2.imwrite(str(out / f"wrist-{stamp}-{color}-trial{trial}.jpg"), cv2.cvtColor(first["wrist"], cv2.COLOR_RGB2BGR))
            if frames and rows:
                # Ctrl+C may interrupt the last tick between the snapshot and its CSV row.
                try:
                    save_video(out / f"grasp-{stamp}-{color}-trial{trial}.mp4", frames[:len(rows)], args.hz)
                except Exception as exc:
                    print(f"录像保存失败，已保留轨迹和首帧。{exc}")
                finally:
                    frames.clear()
            if guided_test:
                ok = test.record(stamp, returned=returned, first=first, reason=reason)
            elif test:
                ok = test.record(stamp, returned=returned)
            else:
                prompt = "已回位，请评分 " if returned else "确认夹爪空置且路径清空，提交后回位 "
                ok = input("y=成功 n=失败 w=搬错颜色。" + prompt).strip().lower()[:1] or "?"
            analyze(out / f"color-{stamp}-{color}-trial{trial}.csv")
            with summary.open("a", newline="") as fh:
                w = csv.writer(fh)
                if args.act_fade:
                    if new_file:
                        w.writerow(["time", "policy", "color", "result", "ticks", "slow_ticks",
                                    "fade", "temporal_ensemble", "stop_reason", "voice_text"])
                    w.writerow([stamp, args.policy_path, color, ok, len(rows), slow, args.fade, ENSEMBLE,
                                reason, listener_text(listener)])
                else:
                    if new_file:
                        w.writerow(["time", "policy", "color", "result", "ticks", "slow_ticks", "smooth", "blend", "replan", "voice_text"])
                    w.writerow([stamp, args.policy_path, color, ok, len(rows), slow, args.smooth, args.blend, args.replan, listener_text(listener)])
                new_file = False
            if not returned:
                print("回到起始姿势 ...")
                return_home(robot, home)
        if test or single_pick:
            input("请托住从臂，按回车断扭退出 ")
    except HomeError as exc:
        print(exc)
        input("请托住从臂，按回车断扭退出 ")
        raise SystemExit(1) from exc
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
