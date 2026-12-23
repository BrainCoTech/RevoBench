"""Step buttons and Run All must operate on one session, including after a pause."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"


class DeskUI(unittest.TestCase):
    def setUp(self):
        modules = {
            "revobench." + p.stem: MagicMock()
            for p in ROOT.glob("*.py")
            if p.stem not in ("skills", "__init__")
        }
        ui = MagicMock()
        ui.Button.side_effect = lambda title, **kw: SimpleNamespace(text=title, **kw)
        modules["omni"] = SimpleNamespace(ui=ui)
        with patch.dict(sys.modules, modules):
            spec = importlib.util.spec_from_file_location("revobench.skills", ROOT / "skills.py")
            panel = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(panel)
        self.create = panel.Manipulation
        panel.Burger.actions = ("Base", "Patty", "Cheese", "Tomato", "Lettuce", "Top")
        panel.monotonic = MagicMock(return_value=0)
        ctrl = panel.DESK_TASKS["desk_books"]
        ctrl.actions = ("Close Book", "Shelve Orbit", "Shelve Atlas")
        self.session = self.create.return_value
        self.task = self.session.task
        self.task.targets = ("cover", "book", "atlas")
        self.task.run.side_effect = lambda *_: iter(["Moving"])
        self.skills = panel.Skills(MagicMock(), MagicMock(), MagicMock(), MagicMock())
        self.skills.select("desk_books")

    def finish_step(self):
        for _ in range(2):
            self.skills.next_tick = 0
            self.skills.update()

    def test_finish_all_after_an_individual_step(self):
        s = self.skills
        s.buttons[0].clicked_fn()
        self.finish_step()
        self.assertFalse(s.running)
        self.assertEqual(s.run_all.text, "Finish All")
        self.assertEqual([b.enabled for b in s.buttons.values()], [False, True, False])
        s.run_all.clicked_fn()
        self.finish_step()
        self.assertTrue(s.running)
        self.session.close.assert_not_called()
        self.finish_step()
        self.create.assert_called_once()
        self.assertEqual(self.task.run.call_args_list, [call(self.session, i) for i in range(3)])
        self.assertEqual(s.touch.select.call_args_list, [call(n) for n in self.task.targets])
        self.session.close.assert_called_once()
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
        s.select("real2sim_desk_tidy")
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
