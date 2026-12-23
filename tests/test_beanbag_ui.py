"""Exercise the beanbag controls without Kit, a simulator or a policy."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"


class BeanbagUI(unittest.TestCase):
    def setUp(self):
        modules = {
            "revobench." + path.stem: MagicMock()
            for path in ROOT.glob("*.py")
            if path.stem not in ("skills", "__init__")
        }
        modules["revobench.beanbag"] = MagicMock()
        self.factory = modules["revobench.beanbag"].Beanbag
        ui = MagicMock()
        ui.Button.side_effect = lambda title, **kw: SimpleNamespace(text=title, **kw)
        modules["omni"] = SimpleNamespace(ui=ui)
        self.enterContext(patch.dict(sys.modules, modules))
        spec = importlib.util.spec_from_file_location("revobench.skills", ROOT / "skills.py")
        panel = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(panel)
        self.clock = panel.monotonic = MagicMock(return_value=0.0)
        self.skills = panel.Skills(MagicMock(), MagicMock(), MagicMock(), MagicMock())
        self.skills.select("beanbag_toss")
        ui.ComboBox.assert_not_called()
        self.assertEqual(
            {key: button.text for key, button in self.skills.buttons.items()},
            {
                "left_to_right": "Left → Right",
                "right_to_left": "Right → Left",
                "pickup_left": "Pick Up L",
                "pickup_right": "Pick Up R",
                "continuous": "Continuous Toss",
            },
        )
        self.factory.assert_not_called()

    def test_each_skill_can_start_independently_after_reset(self):
        skills = self.skills
        for key, action, options in (
            ("left_to_right", "left_to_right", {}),
            ("right_to_left", "right_to_left", {}),
            ("pickup_left", "pickup", {"pickup_hand": "left"}),
            ("pickup_right", "pickup", {"pickup_hand": "right"}),
            ("continuous", "right_to_left", {}),
        ):
            with self.subTest(skill=key):
                self.assertTrue(all(b.enabled and not b.checked for b in skills.buttons.values()))
                self.assertEqual(skills.buttons[key].identifier, "skill_" + key)
                session = self.factory.return_value = MagicMock()
                session.step.return_value = False
                skills.buttons[key].clicked_fn()
                self.factory.assert_called_with(skills.stage, skills.edits, action, **options)
                self.assertTrue(skills.running and skills.buttons[key].checked)
                self.assertFalse(any(b.enabled for b in skills.buttons.values()))
                for button in skills.buttons.values():
                    button.clicked_fn()
                session.resume.assert_not_called()
                self.assertTrue(skills.update())
                session.show.assert_not_called()
                skills.close()
                session.close.assert_called_once_with()
                self.assertFalse(skills.update())
        self.assertEqual(self.factory.call_count, 5)
        self.assertEqual(skills.edits.Clear.call_count, 5)
        self.assertEqual(skills.touch.select.call_count, 5)
        skills.touch.select.assert_called_with("beanbag")
        skills.touch.bind.assert_not_called()
        self.assertEqual(skills.refresh.call_count, 5)

    def test_continuous_toss_counts_six_catches_then_pauses_in_same_session(self):
        skills = self.skills
        session = self.factory.return_value
        button = skills.buttons["continuous"]
        self.assertEqual(button.identifier, "skill_continuous")
        button.clicked_fn()
        self.assertEqual(self.factory.call_args.args[2], "right_to_left")
        self.assertEqual(skills.beanbag_catches, 0)
        session.step.return_value = False
        skills.update()
        self.assertEqual(skills.beanbag_catches, 0)
        session.step.return_value = True
        for n, side in enumerate(["left", "right"] * 3, 1):
            session.side = side
            self.clock.return_value = skills.next_tick
            self.assertTrue(skills.update())
            self.assertEqual(skills.beanbag_catches, n)
            self.assertEqual(skills.running, n < 6)
            self.assertEqual(button.checked, n < 6)
        self.assertIn("6 catches", skills.status.text)
        self.assertEqual(
            session.resume.call_args_list,
            [call("left_to_right"), call("right_to_left")] * 2 + [call("left_to_right")],
        )
        self.assertFalse(skills.update())
        self.assertTrue(button.enabled and skills.buttons["right_to_left"].enabled)
        skills.beanbag("continuous")
        self.assertEqual(skills.beanbag_catches, 0)
        session.resume.assert_called_with("right_to_left")
        session.close.assert_not_called()
        self.factory.assert_called_once()
        skills.edits.Clear.assert_called_once_with()

    def test_continuous_from_left_grasp_stops_on_drop_without_pickup(self):
        skills = self.skills
        session = self.factory.return_value
        session.side = "left"
        session.step.return_value = True
        skills.beanbag("right_to_left")
        skills.update()
        skills.beanbag("continuous")
        session.resume.assert_called_once_with("left_to_right")
        session.step.side_effect = RuntimeError("Dropped beanbag")
        skills.update()
        self.assertIn("Reset to retry", skills.status.text)
        self.assertFalse(skills.running)
        self.assertFalse(any(b.enabled for b in skills.buttons.values()))
        session.resume.assert_called_once_with("left_to_right")
        session.close.assert_called_once_with()

    def test_pickup_then_alternating_tosses_keep_the_same_grasp(self):
        skills = self.skills
        for first, other in (("left", "right"), ("right", "left")):
            with self.subTest(hand=first):
                session = self.factory.return_value = MagicMock()
                session.step.return_value = True
                skills.buttons["pickup_" + first].clicked_fn()
                for side, dest in ((first, other), (other, first)):
                    session.side = side
                    self.assertTrue(skills.update())
                    self.assertFalse(skills.running)
                    self.assertIn(side.title(), skills.status.text)
                    key = f"{side}_to_{dest}"
                    self.assertEqual(
                        [k for k, b in skills.buttons.items() if b.enabled], [key, "continuous"]
                    )
                    self.assertFalse(any(b.checked for b in skills.buttons.values()))
                    self.clock.return_value += 10
                    self.assertFalse(skills.update())
                    for button in skills.buttons.values():
                        if not button.enabled:
                            button.clicked_fn()
                    session.resume.assert_not_called()
                    skills.buttons[key].clicked_fn()
                    session.resume.assert_called_once_with(key)
                    session.resume.reset_mock()
                    self.assertTrue(skills.running)
                self.assertEqual(session.step.call_count, 2)
                session.close.assert_not_called()
                skills.close()
        self.assertEqual(self.factory.call_count, 2)
        self.assertEqual(skills.edits.Clear.call_count, 2)
        self.assertEqual(skills.refresh.call_count, 6)

    def test_manual_control_reset_or_scene_switch_closes_active_or_paused_session(self):
        skills = self.skills
        for paused in (True, False):
            for action in ("left", "right", "reset", "switch"):
                with self.subTest(paused=paused, action=action):
                    skills.select("beanbag_toss")
                    session = self.factory.return_value = MagicMock(side="right")
                    session.step.return_value = paused
                    skills.buttons["left_to_right"].clicked_fn()
                    self.assertTrue(skills.update())
                    self.assertEqual(skills.running, not paused)
                    if action == "switch":
                        skills.select("pen_spin")
                    elif action == "reset":
                        skills.close()
                    else:
                        skills.takeover(action)
                    session.close.assert_called_once_with()
                    self.assertIsNone(skills.session)
                    self.assertFalse(skills.running or skills.update())

    def test_errors_require_reset(self):
        skills = self.skills
        for failure in ("start", "step", "resume"):
            with self.subTest(failure=failure):
                session = self.factory.return_value = MagicMock(side="left")
                session.step.return_value = True
                self.factory.side_effect = (
                    OSError("Missing checkpoint") if failure == "start" else None
                )
                if failure == "step":
                    session.step.side_effect = RuntimeError("Missed catch")
                session.resume.side_effect = ValueError("Cannot resume")
                skills.buttons["right_to_left"].clicked_fn()
                skills.update()
                if failure == "resume":
                    skills.buttons["left_to_right"].clicked_fn()
                if failure != "start":
                    session.close.assert_called_once_with()
                self.assertIn("Reset to retry", skills.status.text)
                self.assertFalse(skills.running)
                self.assertFalse(any(b.enabled for b in skills.buttons.values()))
                skills.close()
                self.assertTrue(all(b.enabled for b in skills.buttons.values()))
