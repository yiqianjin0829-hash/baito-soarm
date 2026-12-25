"""Guided SO-101 recording for SmolVLA, LeRobot 0.7.0. No policy commands."""
import argparse
import json
import sys
from pathlib import Path

from rollout_color import FOLLOWER, TOP, WRIST, make_cameras
from v5_guide import COLORS, STAGES, describe, guide, measure, plan

LEADER = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79018724-if00"
BASE = Path.home() / ".cache/huggingface/lerobot/local"
FPS = 30


def open_dataset(rec, root, rows, robot, processors):
    """Keep a versioned plan alongside LeRobot metadata. Never append to an unrelated dataset."""
    features = rec.combine_feature_dicts(
        rec.aggregate_pipeline_dataset_features(
            pipeline=processors[0], initial_features=rec.create_initial_features(action=robot.action_features),
            use_videos=True),
        rec.aggregate_pipeline_dataset_features(
            pipeline=processors[2], initial_features=rec.create_initial_features(observation=robot.observation_features),
            use_videos=True))
    options = dict(repo_id="local/" + root.name, root=root, image_writer_threads=8)
    version = rows[0].get("阶段", "V7" if "布局" in rows[0] else "V5").lower()
    manifest = root / "meta" / f"{version}_plan.json"
    if root.exists():
        if not manifest.is_file() or json.loads(manifest.read_text()) != rows:
            raise ValueError(f"{root} 缺少匹配的示教计划，未追加数据。")
        dataset = rec.LeRobotDataset.resume(**options)
        try:
            rec.sanity_check_dataset_robot_compatibility(dataset, robot, FPS, features)
        except Exception:
            dataset.finalize()
            raise
        return dataset
    dataset = rec.LeRobotDataset.create(**options, fps=FPS, features=features, robot_type=robot.robot_type,
                                        metadata_buffer_size=1)
    manifest.write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    return dataset


def prompt(text):
    if input(text + "　回车继续，其他输入退出 ").strip():
        raise StopSession


class StopSession(Exception):
    pass


def phase(rec, robot, leader, processors, message, dataset=None, task=None):
    """Record one demonstration or teleoperate the unrecorded recovery approach."""
    from lerobot.utils.keyboard_input import TerminalKeyListener

    prompt(message + "。扶好主臂，确认从臂工作区清空。")
    events = {"exit_early": False, "key": None}

    def on_key(key):
        if key in ("right", "left", "esc") and events["key"] is None:
            events.update(key=key, exit_early=True)

    listener = TerminalKeyListener(on_key)
    listener.start()
    try:
        print("● 正在录制，→ 成功保存，← 丢弃重录，Esc 丢弃退出" if dataset is not None
              else "○ 仅主从跟随，不录制。→ 停止跟随，Esc 退出", flush=True)
        rec.record_loop(robot=robot, teleop=leader, events=events, fps=FPS, dataset=dataset,
                        teleop_action_processor=processors[0], robot_action_processor=processors[1],
                        robot_observation_processor=processors[2], single_task=task, control_time_s=60)
    finally:
        listener.stop()
    if events["key"] == "esc":
        raise StopSession
    if not events["key"]:
        print("已超时，当前段未保存。")
    return events["key"] == "right"


def collect(rec, dataset, robot, leader, processors, rows, count):
    from record_color import TASKS

    end = min(len(rows), dataset.num_episodes + count)
    args = (rec, robot, leader, processors)
    # Reset uses the same direct SO-101 joint mapping as the default teleop
    # processors. It never gets a dataset, and the window starts paused.
    def reset_step():
        robot.send_action(leader.get_action())

    while True:
        index = dataset.num_episodes
        if index >= end:
            # Offer reset even for --num 1 and after the last planned episode.
            guide(robot, rows[min(index, len(rows) - 1)], reset_step=reset_step, finished=True)
            return
        row = rows[index]
        print(f"\n已保存 {index}/{len(rows)}　{describe(row)}")
        if not guide(robot, row, reset_step=reset_step):
            raise StopSession
        obs = robot.get_observation()
        hint, ok = measure(obs["top"], row)
        if not ok:
            print(hint)
            if input("画面提示未对齐。回车重新摆放，已目视确认可输入 y 继续 ").strip().lower() != "y":
                continue
        color = "red" if row["指令"] == "r" else "blue"
        goal = f"搬{COLORS[row['指令']]}块（{row['目标点']}）"
        if row["纠偏起点"]:
            if not phase(*args, f"不录制，{goal}。张开夹爪，在目标上方{row['纠偏起点']}约半个块宽，悬停按 →"):
                continue
            goal += "，从当前位置对准后再下降夹取"
        saved = phase(*args, "准备录制，" + goal, dataset, TASKS[color])
        if saved and dataset.has_pending_frames():
            print("正在保存，跟随已暂停。")
            dataset.save_episode()
            print(f"已保存 {dataset.num_episodes}/{len(rows)}　{dataset.repo_id}")
        else:
            if dataset.has_pending_frames():
                dataset.clear_episode_buffer()
            print("未保存，重录同一条。")


def record(root, rows, count):
    from lerobot.scripts import lerobot_record as rec
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

    robot = SO101Follower(SO101FollowerConfig(port=FOLLOWER, id="so101_follower", use_degrees=True,
                                              position_p_coefficient=24, cameras=make_cameras(WRIST, TOP)))
    leader = SO101Leader(SO101LeaderConfig(port=LEADER, id="so101_leader", use_degrees=True))
    processors = rec.make_default_processors()
    prompt("请支撑从臂，清空工作区。连接将上扭矩，开始跟随后从臂会直接跟随主臂。")
    try:
        leader.connect(calibrate=False)
        robot.connect(calibrate=False)
        if not robot.is_calibrated or not leader.is_calibrated:
            raise RuntimeError("主臂或从臂校准不匹配，未启动跟随。")
        dataset = open_dataset(rec, root, rows, robot, processors)
        with rec.VideoEncodingManager(dataset):
            try:
                collect(rec, dataset, robot, leader, processors, rows, count)
            except (StopSession, KeyboardInterrupt):
                if dataset.has_pending_frames():
                    dataset.clear_episode_buffer()
                print("停止录制，已保存的条目保留。")
    finally:
        try:
            if robot.is_connected:
                try:
                    input("请托住从臂，按回车断扭退出 ")
                finally:
                    robot.disconnect()
        finally:
            if leader.is_connected:
                leader.disconnect()


def main():
    parser = argparse.ArgumentParser(description="V5 双点红蓝示教，默认自动续录固定点数据")
    parser.add_argument("--stage", choices=STAGES, default="fixed")
    parser.add_argument("--num", type=int, default=12, help="本次新增条数，默认 12")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan-only", action="store_true", help="只列出计划")
    mode.add_argument("--preview-only", action="store_true", help="只连俯视相机，查看下一条摆放")
    args = parser.parse_args()
    if args.num < 1:
        parser.error("--num 必须大于 0")
    rows = plan(args.stage)
    guided = args.stage in ("v7", "v8")
    root = BASE / (f"red_blue_{args.stage}_supplement" if guided else "red_blue_v5_" + args.stage)
    info = root / "meta/info.json"
    n = int(json.loads(info.read_text())["total_episodes"]) if info.exists() else 0
    print(f"{root}　已保存 {n}/{len(rows)}")
    if args.plan_only:
        for row in rows:
            print("✓" if row["轮次"] <= n else " ", describe(row))
        return
    if n >= len(rows):
        print("本阶段已录完。")
        return
    if guided:
        if root.exists():
            manifest = root / "meta" / f"{args.stage}_plan.json"
            if not manifest.is_file() or json.loads(manifest.read_text()) != rows:
                parser.error(f"已有数据与 {args.stage.upper()} 计划不一致，未连接设备。")
        print(describe(rows[n]))
        print("每条开始前会显示俯视画面。暂停跟随后按红蓝圆圈摆放，按画面方向微调。")
        print("确认摆放、手离开工作区后回终端按回车录制。录制中 → 保存，← 重录，Esc 退出。")
    devices = [TOP] if args.preview_only else [TOP, WRIST, FOLLOWER, LEADER]
    missing = [p for p in devices if not Path(p).exists()]
    if missing:
        parser.error("未检测到设备，未连接任何硬件\n" + "\n".join(missing))
    if args.preview_only:
        from lerobot.cameras.opencv import OpenCVCamera

        cam = OpenCVCamera(make_cameras(WRIST, TOP)["top"])

        class CameraView:
            def get_observation(self):
                return {"top": cam.read_latest()}

        cam.connect()
        try:
            guide(CameraView(), rows[n])
        finally:
            cam.disconnect()
        return
    if not sys.stdin.isatty():
        parser.error("请在交互式终端中录制，以便用方向键控制。")
    try:
        record(root, rows, args.num)
    except (StopSession, KeyboardInterrupt):
        print("已退出。")


if __name__ == "__main__":
    main()
