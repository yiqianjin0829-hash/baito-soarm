"""Offline tests. No cameras, serial ports, or network access required."""
import tempfile
import unittest
import os
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import record_v5 as v5
from v5_guide import STAGES, measure, plan


def image(row):
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    for p in ("A", "B"):
        x, y = row[p+"点x"], row[p+"点y"]
        frame[y-15:y+16, x-15:x+16] = (225, 0, 0) if row[p+"点颜色"] == "红" else (0, 0, 180)
    return frame


class PlanTest(unittest.TestCase):
    def test_v7(self):
        from v5_guide import describe

        rows = plan("v7")
        self.assertEqual(len(rows), 48)
        self.assertEqual(len({(r[p+"点x"], r[p+"点y"]) for r in rows for p in "AB"}), 24)
        self.assertIn("红蓝换位", describe(rows[2]))
        self.assertIn("布局 12/12", describe(rows[-1]))
        for row in rows:
            message, aligned = measure(np.roll(image(row), -8, axis=0), row)
            self.assertFalse(aligned)
            self.assertIn("下移 8", message)

    @unittest.skipUnless(os.getenv("DISPLAY"), "Tk requires a display")
    def test_v7_captions(self):
        import tkinter as tk
        from position_test import _guide_text

        win = tk.Tk()
        win.withdraw()
        try:
            label = tk.Label(win)
            for message in ("红块 向右移动", "蓝块 已对齐"):
                _guide_text(label, message)
                self.assertTrue(label["image"] or label["text"] == message)
        finally:
            win.destroy()

    def test_balance(self):
        for stage, repeats in STAGES.items():
            rows = plan(stage)
            counts = Counter((r["A点颜色"], r["指令"]) for r in rows)
            self.assertEqual(sorted(counts.values()), [repeats]*4)
            for row in rows:
                self.assertEqual(row[row["目标点"]+"点颜色"], v5.COLORS[row["指令"]])
                frame = image(row)
                self.assertTrue(measure(frame, row)[1])
                self.assertTrue(np.array_equal(frame, image(row)))
            for a, b in zip(rows[::2], rows[1::2]):
                self.assertEqual(a["A点颜色"], b["A点颜色"])
                self.assertNotEqual(a["指令"], b["指令"])

    def test_placement(self):
        row = plan("fixed")[0]
        frame = image(row)
        self.assertIn("左移 9", measure(np.roll(frame, 9, axis=1), row)[0])
        self.assertFalse(measure(frame[:, :, ::-1], row)[1])
        self.assertFalse(measure(np.zeros_like(frame), row)[1])

    @unittest.skipUnless(os.getenv("DISPLAY"), "Tk requires a display")
    def test_reset_window(self):
        import tkinter as tk

        row = plan("fixed")[0]
        robot = Mock()
        robot.get_observation.return_value = {"top": image(row)}
        win = tk.Tk()
        win.withdraw()
        calls = []

        def buttons():
            return [w for w in win.winfo_children() if isinstance(w, tk.Button)]

        def start():
            calls.append("start")
            buttons()[1].invoke()  # enable following

        def step():
            calls.append("move")
            done, toggle = buttons()
            done.invoke()  # disabled during following
            toggle.invoke()
            win.after(30, done.invoke)

        win.after(50, start)
        win.after(2000, lambda: win.tk.call(win.protocol("WM_DELETE_WINDOW")))
        with patch("tkinter.Tk", return_value=win):
            self.assertTrue(v5.guide(robot, row, reset_step=step))
        self.assertEqual(calls, ["start", "move"])

    def test_record_and_resume(self):
        # Exercise LeRobot's real record_loop, encoders and metadata against simulated observations.
        from lerobot.scripts import lerobot_record as rec
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
        robot = SO101Follower(SO101FollowerConfig(port="mock", id="mock",
                              cameras=v5.make_cameras(v5.WRIST, v5.TOP)))
        leader = SO101Leader(SO101LeaderConfig(port="mock", id="mock"))
        processors = rec.make_default_processors()
        keys = iter(["left", "right", "right", "right", "right", "right", "esc"])
        listeners = []

        class Keys:
            def __init__(self, on_key):
                self.on_key = on_key
                self.key = next(keys)
                self.ticks = 0

            def start(self):
                listeners.append(self)

            def stop(self):
                listeners.pop()

        def tick(action):
            listener = listeners[-1]
            listener.ticks += 1
            if listener.ticks == 8:
                listener.on_key(listener.key)
            return action

        robot.send_action = tick
        # Deliberately different mock poses must not block the operator's start.
        leader.get_action = lambda: dict.fromkeys(robot.action_features, 14.0)
        rows = plan("v7")
        frame = image(rows[0])
        robot.get_observation = lambda: dict(dict.fromkeys(robot.action_features, 0.0), top=frame, wrist=frame)
        with (tempfile.TemporaryDirectory() as d,
              patch("lerobot.utils.keyboard_input.TerminalKeyListener", Keys),
              patch("record_v5.prompt"), patch("record_v5.guide", return_value=True) as show):
            root = Path(d)/"local/v5test"
            for i in range(2):
                ds = v5.open_dataset(rec, root, rows, robot, processors)
                with rec.VideoEncodingManager(ds):
                    self.assertEqual(i, ds.num_episodes)
                    v5.collect(rec, ds, robot, leader, processors, rows, 1)
                    self.assertEqual(ds.num_episodes, i+1)
            self.assertEqual([(a.args[1]["轮次"], a.kwargs.get("finished", False))
                              for a in show.call_args_list],
                             [(1, False), (1, False), (2, True), (2, False), (3, True)])
            self.assertTrue(all(callable(a.kwargs["reset_step"]) for a in show.call_args_list))
            self.assertEqual(ds.meta.total_frames, 16)
            with self.assertRaises(ValueError):
                v5.open_dataset(rec, root, plan("shift"), robot, processors)
            recovery = plan("recovery")
            frame = image(recovery[0])
            ds = v5.open_dataset(rec, root.parent/"v5recovery", recovery, robot, processors)
            with rec.VideoEncodingManager(ds):
                v5.collect(rec, ds, robot, leader, processors, recovery, 1)
                self.assertEqual(ds.meta.total_frames, 8)  # unrecorded approach excluded
                with self.assertRaises(v5.StopSession):
                    v5.collect(rec, ds, robot, leader, processors, recovery, 1)
                ds.clear_episode_buffer()
                self.assertEqual(ds.num_episodes, 1)


if __name__ == "__main__":
    unittest.main()
