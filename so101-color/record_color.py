"""Record red/blue block demonstrations for a language-conditioned policy (SmolVLA).

Both blocks are on the table in every episode. Episodes come in pairs that share one
block layout: one episode with the red instruction and one with the blue instruction,
so the policy can only tell them apart by reading the instruction, not by position.
The order inside a pair alternates (red->blue, then blue->red, ...).

This wraps `lerobot-record` (lerobot 0.7.0) and only swaps the task string per episode;
every other option is passed straight through. Run it exactly like lerobot-record:

    python record_color.py --robot.type=so101_follower ... --dataset.single_task=unused ...

Workflow for each pair:
  1. Place both blocks at random positions. The script says which colour to move.
  2. Record that episode with the leader arm.
  3. During the reset phase, put the moved block back on the SAME spot it started from.
  4. Record the other colour. After that, shuffle both blocks for the next pair.
"""
import logging

import lerobot.scripts.lerobot_record as rec
from lerobot.utils.utils import say

TASKS = {
    "red": "Put the red block into the tape roll",
    "blue": "Put the blue block into the tape roll",
}


def color_for(episode_index: int) -> str:
    pair, second = divmod(episode_index, 2)
    first = "red" if pair % 2 == 0 else "blue"
    other = "blue" if first == "red" else "red"
    return other if second else first


COLOR_ZH = {"red": "红色", "blue": "蓝色"}


def layout_hint(episode_index: int) -> str:
    if episode_index % 2 == 0:
        return "新的一组：两个方块都重新随机摆放"
    return "同一组：把刚才搬走的方块放回原来的位置，另一个不动"


def announce_recording(episode_index: int) -> None:
    color = color_for(episode_index)
    bar = "#" * 64
    print(f"\n{bar}\n  ● 正在录制  第 {episode_index} 条：搬【{COLOR_ZH[color]}】方块\n"
          f"    搬完按 → 结束这一条（只按一次）；搬错了按 ← 重录\n{bar}\n", flush=True)


def announce_reset(next_index: int, rerecord: bool) -> None:
    color = color_for(next_index)
    bar = "-" * 64
    what = "重录" if rerecord else "下一条"
    print(f"\n{bar}\n  ○ 重置阶段（不录制，不限时）\n"
          f"    {what}是第 {next_index} 条：搬【{COLOR_ZH[color]}】方块\n"
          f"    {layout_hint(next_index) if not rerecord else '把方块摆回这一条开始时的位置'}\n"
          f"    摆好、主臂回到起始姿势后，按 → 开始录制\n{bar}\n", flush=True)
    say(f"Reset. Next {color}", blocking=False)


_original_record_loop = rec.record_loop
_state = {"current": None}


def record_loop(*args, **kwargs):
    dataset = kwargs.get("dataset")
    events = kwargs.get("events", {})
    if dataset is not None:  # recording phase
        idx = dataset.num_episodes
        if _state["current"] is None:  # very first episode of this session: say what to do
            print(f"\n第一条要搬【{COLOR_ZH[color_for(idx)]}】方块（{layout_hint(idx)}）。", flush=True)
        announce_recording(idx)
        say(color_for(idx), blocking=False)
        kwargs["single_task"] = TASKS[color_for(idx)]
        logging.info(f"episode {idx} task: {kwargs['single_task']}")
        _state["current"] = idx
    elif _state["current"] is not None:  # reset phase
        rerecord = bool(events.get("rerecord_episode"))
        announce_reset(_state["current"] if rerecord else _state["current"] + 1, rerecord)
    return _original_record_loop(*args, **kwargs)


def first_episode_index(argv) -> int:
    """0 for a new dataset; the saved episode count when resuming (--dataset.root=...)."""
    import json
    import sys
    from pathlib import Path

    root = next((a.split("=", 1)[1] for a in argv if a.startswith("--dataset.root=")), None)
    if not root or not any(a in ("--resume=true", "--resume=True") for a in argv):
        return 0
    info = Path(root) / "meta" / "info.json"
    try:
        return int(json.loads(info.read_text())["total_episodes"])
    except (OSError, KeyError, ValueError):
        print(f"无法读取 {info}，按第 0 条处理", file=sys.stderr)
        return 0


if __name__ == "__main__":
    import sys

    rec.record_loop = record_loop
    first = first_episode_index(sys.argv[1:])
    print(f"\n第一条是第 {first} 条：搬【{COLOR_ZH[color_for(first)]}】方块。{layout_hint(first)}。")
    print("程序一连上机械臂就会立刻开始录第一条。")
    input("方块摆好、主臂放在起始姿势后，按回车开始 ... ")
    rec.main()
