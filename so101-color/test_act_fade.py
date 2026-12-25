"""Offline ACT preprocessing and control tests. No robot or cameras."""
import unittest
from unittest.mock import Mock, patch
from pathlib import Path
import tempfile
import csv

import numpy as np

from act_fade import ActPlayer, fade_view, fade_pair, check_target
from rollout_color import V5Release, act_pick


def scene():
    top = np.full((480, 640, 3), 148, dtype=np.uint8)
    wrist = top.copy()
    top[310:342, 295:327] = (185, 5, 5)
    top[238:270, 332:364] = (7, 10, 180)
    wrist[50:132, 48:130] = (7, 10, 180)
    wrist[240:340, 310:410] = (185, 5, 5)
    return {"top": top, "wrist": wrist}


class FadeTests(unittest.TestCase):
    def test_raw_act_inputs_bypass_filter_and_ignore_color(self):
        player = ActPlayer.__new__(ActPlayer)
        player.strength = 0.0
        player.joints = ["gripper"]
        player.pre = lambda batch: batch
        obs = {**scene(), "gripper.pos": 8.0}
        with patch("act_fade.fade_pair", side_effect=AssertionError("unexpected filter")):
            for color in ("red", "blue"):
                batch = player.inputs(obs, color)
                for cam in ("top", "wrist"):
                    rgb = batch["observation.images." + cam][0].permute(1, 2, 0).numpy()
                    np.testing.assert_array_equal(rgb, obs[cam].astype(np.float32) / 255)
                self.assertEqual(batch["observation.state"].item(), 8.0)

    def test_both_views_and_targets(self):
        original = scene()
        for color, channel in (("red", 0), ("blue", 2)):
            self.assertIsNone(check_target(original["top"], color))
            faded = fade_pair(original, color)
            for cam, im in original.items():
                target = im[..., channel] > 160
                other = im[..., 2-channel] > 160
                np.testing.assert_array_equal(faded[cam][target], im[target])
                np.testing.assert_array_equal(faded[cam][other], 148)
                np.testing.assert_array_equal(fade_view(im, cam, color, 0), im)
                np.testing.assert_array_equal(im, scene()[cam])

    def test_full_fill_includes_edge_and_preserves_partial_override(self):
        top = scene()["top"]
        top[242:260, 331] = 85  # dark edge outside the blue HSV mask
        full = fade_view(top, "top", "red")
        np.testing.assert_array_equal(full[242:260, 331], 148)
        partial = fade_view(top, "top", "red", 0.95)
        np.testing.assert_array_equal(partial[250, 345], [141, 141, 150])

    def test_missing_and_duplicate(self):
        top = scene()["top"]
        top[238:270, 332:364] = 148
        self.assertIsNotNone(check_target(top, "blue"))
        np.testing.assert_array_equal(top, fade_view(top, "top", "red"))
        top[238:270, 332:364] = (180, 5, 5)
        self.assertIsNotNone(check_target(top, "red"))
        with self.assertRaises(KeyError):
            fade_pair({"top": top}, "red")

    def test_adjacent_and_rim(self):
        top = scene()["top"]
        top[305:332, 271:295] = (7, 10, 180)
        top[238:270, 332:364] = 148
        top[313:344, 208:224] = (7, 10, 180)
        self.assertIsNone(check_target(top, "blue"))
        faded = fade_view(top, "top", "red", 1.)
        np.testing.assert_array_equal(faded[305:332, 271:295], 148)
        np.testing.assert_array_equal(faded[310:342, 295:327], top[310:342, 295:327])
        np.testing.assert_array_equal(faded[313:344, 208:224], top[313:344, 208:224])

    def test_act_release_far_pickup(self):
        release = V5Release(12)
        steps = [(9, 22), (9, 13), (27, 13), (27, 17), (27, 18), (27, 20)]
        events = [release.update({"gripper.pos": g, "shoulder_pan.pos": p}) for p, g in steps]
        self.assertFalse(any(events[:-1]))
        self.assertEqual(events[-1], release.RELEASED)

    def test_keyboard_without_preview(self):
        with patch("builtins.input", side_effect=["r", "b", "q"]):
            self.assertEqual([act_pick(None) for _ in range(3)], ["red", "blue", None])

    def test_voice_retry_and_exit_without_preview(self):
        listener = Mock()
        listener.listen_once.side_effect = [(None, "red or blue"), ("red", "red")]
        with patch("builtins.input", side_effect=["", "", "q"]):
            self.assertEqual(act_pick(listener), "red")
            self.assertIsNone(act_pick(listener))
        self.assertEqual(listener.listen_once.call_count, 2)

    def test_voice_to_act_and_single_return(self):
        from contextlib import ExitStack
        import rollout_color as rc
        img = scene()
        home = {**rc.V5_HOME, **img}
        robot = Mock()
        robot.get_observation.side_effect = [home] + [
            {**home, "shoulder_pan.pos": pan, "gripper.pos": grip}
            for pan, grip in [(-37, 24), (-37, 13), (20, 13), (20, 16), (20, 17), (20, 19), (20, 20)]]
        with ExitStack() as stack:
            enter = stack.enter_context
            folder = enter(tempfile.TemporaryDirectory())
            player = enter(patch("act_fade.ActPlayer")).return_value
            player.step.return_value = (np.zeros(6), True, 17.)
            enter(patch("lerobot.robots.so_follower.SO101Follower", return_value=robot))
            enter(patch.object(rc, "make_cameras", return_value={}))
            enter(patch.object(rc, "prepare_home", return_value=home))
            back = enter(patch.object(rc, "return_home"))
            enter(patch.object(rc, "load_policy", side_effect=AssertionError("wrong policy")))
            enter(patch("position_test.preview", side_effect=AssertionError("unexpected preview")))
            enter(patch("act_fade.preview_pair", side_effect=AssertionError("unexpected preview")))
            listener = enter(patch("voice_command.Listener")).return_value
            listener.listen_once.return_value = ("blue", "Take the blue one")
            listener.last_text = "Take the blue one"
            enter(patch("builtins.input", side_effect=["", "y", "q", ""]))
            enter(patch("sys.argv", ["rollout_color.py", "--voice", "--act-fade", "--policy-path",
                                      "unused", "--output", folder]))
            # Exercise CLI parsing without testing local device discovery.
            for flag in ("FOLLOWER", "TOP", "WRIST"):
                enter(patch.object(rc, flag, folder))
            rc.main()
            self.assertEqual(player.target, "blue")
            self.assertEqual(robot.send_action.call_count, 5)
            player.start.assert_called_once()
            back.assert_called_once_with(robot, rc.V5_HOME)
            robot.disconnect.assert_called_once()
            with (Path(folder) / "color_trials.csv").open() as f:
                row = next(csv.DictReader(f))
            self.assertEqual((row["color"], row["fade"], row["temporal_ensemble"]), ("blue", "1.0", "0.01"))


if __name__ == "__main__":
    unittest.main()
