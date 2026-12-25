"""Offline checks for the guided layout comparison and separate V8 supplement."""
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from pairing_test import PairingTest, read_pairs, show, wrist_pixels
from test_record_v5 import image
from v5_guide import measure, plan


def pair(row):
    return frozenset((row[p+"点x"], row[p+"点y"]) for p in "AB")


class PairingTests(unittest.TestCase):
    def test_holdout_resume_and_summary(self):
        from io import StringIO
        trained = set(map(pair, plan("v7") + plan("fixed") + plan("v8")))
        with TemporaryDirectory() as tmp, patch("sys.stdout", new_callable=StringIO) as log:
            test = PairingTest(tmp, "model", holdout=True)
            self.assertEqual(len(set(map(pair, test.plan))), 4)
            for r in test.plan:
                self.assertNotIn(pair(r), trained)
                rgb = image(r)
                self.assertTrue(measure(rgb, r)[1])
                answer = "n" if r["轮次"] in (6, 8) else "y"
                with patch("builtins.input", return_value=answer):
                    test.record("test", first={"top":rgb, "wrist":rgb}, returned=True, reason="mock")
                test = PairingTest(tmp, "model", holdout=True)
                self.assertEqual(test.index, r["轮次"])
            self.assertTrue(test.done)
            test.summary()
            self.assertIn("最终放入 14/16", log.getvalue())
            self.assertIn("最终放入 14/14", log.getvalue())
            self.assertEqual(PairingTest(tmp, "model").index, 0)
            with self.assertRaises(ValueError):
                PairingTest(tmp, "other", holdout=True)

    def test_two_types_of_matched_pairs(self):
        import pandas as pd
        from analyze_v7_pairs import compare, compare_fixed_targets, point

        rows = read_pairs()
        for r in rows:
            x, y = point(r, r["目标点"])
            r.update(实测目标x=x, 实测目标y=y, 估计闭爪x=x, 估计闭爪y=y, 距实际目标px=0, 结果="y")
        data = pd.DataFrame(rows)
        moving = compare(data)
        fixed = compare_fixed_targets(data)
        self.assertEqual(len(moving), 8)
        self.assertEqual(len(fixed), 8)
        self.assertTrue((moving["跟随比例"] == 1).all())
        self.assertTrue((fixed["目标复位误差px"] == 0).all())
        self.assertIn((2, 3), list(zip(moving["原轮次"], moving["新轮次"])))
        self.assertIn((2, 5), list(zip(fixed["原轮次"], fixed["新轮次"])))

    def test_layouts_and_overlap(self):
        rows = read_pairs()
        train = {pair(r) for r in plan("v7") + plan("fixed")}
        supplement = plan("v8")
        self.assertEqual(len(supplement), 24)
        self.assertEqual(len(set(map(pair, supplement))), 6)
        for row in rows:
            self.assertEqual(pair(row) in train, row["类型"] == "原配对")
            self.assertNotIn(pair(row), set(map(pair, supplement)))
            self.assertTrue(measure(image(row), row)[1])
            self.assertGreater(wrist_pixels(image(row), row["指令"]), 0)

    def test_score_resume_and_model_check(self):
        with TemporaryDirectory() as tmp:
            test = PairingTest(tmp, "model")
            with patch("pairing_test.show", return_value=True), patch("builtins.input", side_effect=["p", ""]):
                self.assertEqual(test.pick(Mock()), "red")
            for n, score in enumerate(["rrrr","bnnn","w","y"]+["n"]*12):
                rgb = image(test.plan[n])
                with patch("builtins.input", return_value=score):
                    test.record("test", first={"top":rgb,"wrist":rgb}, returned=True, reason="mock")
                test = PairingTest(tmp, "model")
                self.assertEqual(test.index, n+1)
            self.assertTrue(test.done)
            self.assertEqual([r["结果"] for r in test.scores[:4]], ["y","n","w","y"])
            self.assertEqual(test.scores[2]["首次夹住"], "?")
            self.assertEqual(test.scores[2]["最终放入"], "红")
            self.assertIsNone(test.pick(Mock()))
            with self.assertRaises(ValueError):
                PairingTest(tmp, "different")

    @unittest.skipUnless(os.getenv("DISPLAY"), "Tk requires a display")
    def test_preview_without_devices(self):
        import tkinter as tk
        row=read_pairs()[0]
        win=tk.Tk()
        win.withdraw()
        robot=Mock()
        robot.get_observation.return_value={"top":image(row)}
        def confirm():
            next(c for c in win.winfo_children() if isinstance(c,tk.Button)).invoke()
        win.after(180, confirm)
        with patch("tkinter.Tk", return_value=win):
            self.assertTrue(show(robot,row))
        robot.get_observation.assert_called()
        robot.send_action.assert_not_called()

    def test_connection_waits_for_start(self):
        import rollout_color
        with TemporaryDirectory() as tmp, patch("rollout_color.load_policy",return_value=(Mock(),Mock())), \
             patch("lerobot.robots.so_follower.SO101Follower") as follower, \
             patch("rollout_color.sys.stdin.isatty",return_value=True), patch("builtins.input",return_value=""), \
             patch("rollout_color.Path.exists", return_value=True), \
             patch("sys.argv", ["rollout_color.py","--v7","--pairing-test","--policy-path","model","--output",tmp]):
            with patch("pairing_test.PairingTest") as cls:
                cls.return_value.done=False
                cls.return_value.index=0
                cls.return_value.plan=read_pairs()
                rollout_color.main()
            follower.return_value.connect.assert_not_called()
