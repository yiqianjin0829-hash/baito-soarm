"""Offline checks for the V5 stop rule and voice picker. No hardware needed."""
import unittest
from unittest.mock import Mock, patch

from rollout_color import HomeError, V5_HOME, V5Release, prepare_home, return_after_release, v5_voice_pick
from voice_command import Listener, direct_color


class ReleaseTest(unittest.TestCase):
    def replay(self, samples):
        check = V5Release()
        return [check.update({"shoulder_pan.pos": pan, "gripper.pos": grip}) for pan, grip in samples]

    def test_both_targets_and_brief_noise(self):
        for pan in (-8, -37):
            events = self.replay([(-8, 0), (pan, 23), (pan, 13), (0, 13), (20, 13),
                                  (20, 16), (20, 13), (21, 16), (21, 17), (21, 18)])
            self.assertFalse(any(events[:-1]))
            self.assertIn("松爪", events[-1])

    def test_no_stop_at_home_or_during_open_approach(self):
        self.assertFalse(any(self.replay([(-8, 0), (-7, 25), (-7, 25)] + [(20, 25)] * 4)))

    def test_stop_if_leaving_after_missed_release(self):
        events = self.replay([(-8, 24), (-8, 13), (21, 13), (11, 13)])
        self.assertIn("未确认", events[-1])


class ReturnTest(unittest.TestCase):
    @patch("rollout_color.time.sleep")
    @patch("builtins.input", return_value="")
    def test_initial_alignment_accepts_large_offsets(self, prompt, sleep):
        for joint, delta, steps in (("shoulder_pan.pos", 60, 180), ("gripper.pos", 60, 120),
                                    ("elbow_flex.pos", -5, 60)):
            with self.subTest(joint=joint):
                robot = Mock(is_calibrated=True)
                start = {**V5_HOME, joint: V5_HOME[joint] + delta}
                robot.get_observation.side_effect = [start, start, V5_HOME]
                self.assertEqual(prepare_home(robot, V5_HOME), V5_HOME)
                self.assertEqual(robot.send_action.call_count, steps)
                self.assertAlmostEqual(robot.send_action.call_args.args[0][joint], V5_HOME[joint])

    def test_cancel_or_invalid_reading_sends_no_motion(self):
        robot = Mock(is_calibrated=True)
        invalid = {**V5_HOME, "gripper.pos": float("nan")}
        robot.get_observation.side_effect = [V5_HOME, V5_HOME, invalid]
        with patch("builtins.input", side_effect=["q", ""]):
            self.assertIsNone(prepare_home(robot, V5_HOME))
            with self.assertRaises(HomeError):
                prepare_home(robot, V5_HOME)
        robot.send_action.assert_not_called()

    @patch("rollout_color.time.sleep")
    @patch("rollout_color.glide")
    def test_release_returns_once_and_checks_home(self, glide, sleep):
        robot = Mock()
        robot.get_observation.side_effect = [{"shoulder_pan.pos": 21, "gripper.pos": 18}, V5_HOME]
        self.assertTrue(return_after_release(robot, V5_HOME, V5Release.RELEASED))
        glide.assert_called_once_with(robot, V5_HOME)
        self.assertEqual(robot.get_observation.call_count, 2)

    @patch("rollout_color.time.sleep")
    @patch("rollout_color.glide")
    def test_unconfirmed_or_aborted_does_not_move(self, glide, sleep):
        robot = Mock()
        for reason in ("手动结束", "达到时限", "未确认松爪"):
            self.assertFalse(return_after_release(robot, V5_HOME, reason))
        robot.get_observation.assert_not_called()
        for pan, grip in ((20, 13), (0, 19)):
            robot.get_observation.return_value = {"shoulder_pan.pos": pan, "gripper.pos": grip}
            self.assertFalse(return_after_release(robot, V5_HOME, V5Release.RELEASED))
        glide.assert_not_called()

    @patch("rollout_color.time.sleep")
    @patch("rollout_color.glide")
    def test_wrong_home_stops_next_trial(self, glide, sleep):
        robot = Mock()
        robot.get_observation.side_effect = [{"shoulder_pan.pos": 21, "gripper.pos": 18},
                                             {**V5_HOME, "shoulder_pan.pos": 7}]
        with self.assertRaises(HomeError):
            return_after_release(robot, V5_HOME, V5Release.RELEASED)


class VoiceTest(unittest.TestCase):
    def test_v7_free_placement(self):
        listener = Mock()
        listener.listen_once.return_value = ("blue", "blue")
        with patch("position_test.preview", return_value=True) as show:
            self.assertEqual(v5_voice_pick(Mock(), listener, free_placement=True), "blue")
            self.assertEqual(show.call_args.args[1], {})
            with patch("builtins.input", return_value="r"):
                self.assertEqual(v5_voice_pick(Mock(), None, free_placement=True), "red")
        with patch("position_test.preview", return_value=False):
            self.assertIsNone(v5_voice_pick(Mock(), listener, free_placement=True))
        listener.listen_once.assert_called_once()

    def test_direct_color(self):
        for text in ("Pick the red one.", "Take the red block and put it into the tape roll.", "Red."):
            self.assertEqual(direct_color(text), "red")
        self.assertEqual(direct_color("Take the blue one."), "blue")
        for text in ("", "red or blue", "Stop!", "Don't take the blue one.", "not red", "blue then red"):
            self.assertIsNone(direct_color(text))

    def test_red_misheard_as_right(self):
        for text in ("Take the right one.", "Pick up the right block, please.",
                     "Grab the right cube and put it into the tape roll.", "Ruby.", "Take the ruby one."):
            self.assertEqual(direct_color(text), "red", text)
        for text in ("Right.", "Move right", "Turn right", "Take a right", "Pick the one on the right",
                     "Don't take the right one.", "Take the right one or blue", "Ruby and blue", "All right"):
            self.assertIsNone(direct_color(text), text)

    def test_automatic_correction_preserves_transcript(self):
        listener = Listener.__new__(Listener)
        listener.mic, listener.model = "internal", Mock()
        raw = "Take the right block."
        listener.model.transcribe.return_value = ([Mock(text=raw)], None)
        with patch("voice_command.capture_utterance", return_value=object()) as capture:
            self.assertEqual(listener.listen_once(), ("red", raw))
        capture.assert_called_once_with("internal")
        self.assertEqual(listener.last_text, raw)
        self.assertIn("red", listener.model.transcribe.call_args.kwargs["hotwords"])

    def test_direct_voice_and_neutral_guide(self):
        for color in ("red", "blue"):
            listener = Mock()
            listener.listen_once.return_value = (color, color)
            with patch("position_test.preview", return_value=True) as show, patch("builtins.input") as prompt:
                self.assertEqual(v5_voice_pick(Mock(), listener), color)
                self.assertEqual(show.call_args.args[1], {"A点x":311, "A点y":326, "B点x":348, "B点y":254})
                self.assertTrue(show.call_args.kwargs["circles_only"])
                listener.listen_once.assert_called_once()
                prompt.assert_not_called()

    def test_ambiguity_requires_new_listening_window(self):
        listener = Mock()
        listener.listen_once.side_effect = [(None, "red or blue"), ("red", "red")]
        with patch("position_test.preview", return_value=True) as show, patch("builtins.input") as prompt:
            self.assertEqual(v5_voice_pick(Mock(), listener), "red")
            self.assertEqual(show.call_count, 2)
            prompt.assert_not_called()

    def test_cancel_preview_never_records(self):
        listener = Mock()
        with patch("position_test.preview", return_value=False):
            self.assertIsNone(v5_voice_pick(Mock(), listener))
        listener.listen_once.assert_not_called()

    def test_timeout_clears_previous_target(self):
        listener = Listener.__new__(Listener)
        listener.mic, listener.last_text = None, "blue"
        with patch("voice_command.capture_utterance", return_value=None):
            self.assertEqual(listener.listen_once(), (None, ""))
            self.assertEqual(listener.last_text, "")

    def test_interrupt_stops_recording_and_cleans_up(self):
        listener = Listener.__new__(Listener)
        listener.mic = None
        with patch("voice_command.subprocess.Popen") as popen, \
             patch("builtins.input", side_effect=["", KeyboardInterrupt]):
            with self.assertRaises(KeyboardInterrupt):
                listener.record()
        popen.return_value.terminate.assert_called_once()
        popen.return_value.wait.assert_called_once()
        from pathlib import Path
        self.assertFalse(Path(popen.call_args.args[0][-1]).exists())


if __name__ == "__main__":
    unittest.main()
