"""Step buttons and Run All must operate on one session, including after a pause."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"
DESK_TARGETS = {
    "desk_books": ("cover", "book", "atlas", "alpine"),
    "desk_cup": ("scoop", "lid", "cup_forest_green"),
    "desk_drawer": ("paper_ball_2", "drawer", "eraser", "pocket_stapler", "drawer"),
    "desk_glasses": ("Both temples", "frame"),
    "desk_organization": (
        "paper_ball_2",
        "paper_ball_1",
        "smartphone",
        "over_ear_headphones",
        "switch_key",
    ),
    "desk_pens": ("marker", "blue_pen", "amber_pen", "green_pen"),
}


class DeskUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load the shipped actions and tactile targets, including the inherited ones.
        modules = {
            "revobench." + p.stem: MagicMock()
            for p in ROOT.glob("*.py")
            if p.stem not in ("skills", "__init__", "cup", "glasses", "desk_tidy", *DESK_TARGETS)
        }
        ui = MagicMock()
        ui.Button.side_effect = lambda title, **kw: SimpleNamespace(text=title, **kw)
        modules["omni"] = SimpleNamespace(ui=ui)
        with patch.dict(sys.modules, modules):
            spec = importlib.util.spec_from_file_location("revobench.skills", ROOT / "skills.py")
            panel = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(panel)
        cls.panel = panel
        panel.Burger.actions = ("Base", "Patty", "Cheese", "Tomato", "Lettuce", "Top")
        panel.monotonic = MagicMock(return_value=0)

    def setUp(self):
        self.create = self.panel.Manipulation = MagicMock()
        self.session = self.create.return_value
        self.task = self.session.task
        self.task.targets = self.panel.DESK_TASKS["desk_books"].targets
        self.task.run.side_effect = lambda *_: iter(["Moving"])
        self.skills = self.panel.Skills(MagicMock(), MagicMock(), MagicMock(), MagicMock())
        self.skills.select("desk_books")

    def finish_step(self):
        for _ in range(2):
            self.skills.next_tick = 0
            self.skills.update()

    def test_desk_skill_sequences(self):
        for scene, targets in DESK_TARGETS.items():
            # Run All, one step then Finish All, and all individual buttons.
            for manual in (0, 1, len(targets)):
                with self.subTest(scene=scene, manual=manual):
                    self.check_sequence(scene, targets, manual)

    def check_sequence(self, scene, targets, manual):
        count = len(targets)
        s = self.skills
        s.select(scene)
        self.create.reset_mock()
        s.touch.reset_mock()
        self.assertEqual(len(s.buttons), count)
        self.assertEqual(tuple(b.text for b in s.buttons.values()), s.controller.actions)
        self.task.targets = s.controller.targets
        self.assertEqual(self.task.targets, targets)
        for i in range(count):
            if i <= manual:
                self.assertFalse(s.running)
                self.assertEqual([j for j, b in s.buttons.items() if b.enabled], [i])
                self.assertTrue(s.run_all.enabled)
                self.assertEqual(s.run_all.text, "Finish All" if i else "Run All")
                button = s.buttons[i] if i < manual else s.run_all
                button.clicked_fn()
            self.assertTrue(s.running)
            self.assertFalse(s.run_all.enabled)
            self.session.close.assert_not_called()
            self.finish_step()
        self.create.assert_called_once_with(s.stage, s.edits, scene, s.controller)
        self.assertEqual(self.task.run.call_args_list, [call(self.session, i) for i in range(count)])
        self.assertEqual(s.touch.select.call_args_list, [call(n) for n in targets])
        self.session.close.assert_called_once()
        self.assertFalse(s.running)
        self.assertFalse(s.run_all.enabled)
        self.assertIn("Reset to repeat", s.status.text)

    def test_stop_on_error_or_takeover_and_reset(self):
        s = self.skills
        for stop in (lambda: s.error(RuntimeError("Grip lost")), lambda: s.takeover("left")):
            s.run_all.clicked_fn()
            self.finish_step()
            self.assertTrue(s.running)
            stop()
            self.assertFalse(s.running)
            self.assertFalse(s.run_all.enabled)
            self.assertFalse(any(b.enabled for b in s.buttons.values()))
            s.close()
            self.assertTrue(s.run_all.enabled)
            self.assertEqual(s.index, 0)
            self.assertFalse(s.chaining)
        self.assertFalse(self.panel.has_skills("real2sim_desk_tidy"))
        s.select("fold_glasses")
        self.assertIsNone(s.run_all)

    def test_burger_chains_six_layers_in_one_session(self):
        s = self.skills
        self.task.targets = ("bottom_bun", "patty", "cheese", "tomato", "lettuce", "top_bun")
        for manual in (0, 1):
            with self.subTest(manual=manual):
                s.select("make_burger")
                self.create.reset_mock()
                s.touch.reset_mock()
                if manual:
                    s.buttons[0].clicked_fn()
                    self.finish_step()
                    self.assertEqual(s.run_all.text, "Finish All")
                s.run_all.clicked_fn()
                for _ in range(manual, 6):
                    self.finish_step()
                self.create.assert_called_once()
                self.assertEqual(
                    self.task.run.call_args_list, [call(self.session, i) for i in range(6)]
                )
                self.assertEqual(
                    s.touch.select.call_args_list, [call(n) for n in self.task.targets]
                )
                self.assertIn("Reset to repeat", s.status.text)
