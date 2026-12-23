"""Exercise assembly scheduling and target binding without Kit or a simulator."""

import importlib.util
import sys
import unittest
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"


class Assembly:
    actions = ("Thread Nut", "Mesh Gear", "Insert Plug")
    targets = ("nut", "gear40", "plug")

    def __init__(self):
        self.completed = set()

    def run(self, sim, index):
        sim.command(index, self.sensor)
        yield "Approach"
        self.completed.add(index)


class AssemblyUI(unittest.TestCase):
    def setUp(self):
        ui = MagicMock()
        ui.Button.side_effect = lambda title, **kw: SimpleNamespace(text=title, **kw)
        modules = {
            "revobench." + p.stem: MagicMock()
            for p in ROOT.glob("*.py")
            if p.stem not in ("skills", "__init__")
        }
        modules["revobench.assembly_bench"] = SimpleNamespace(AssemblyBench=Assembly)
        modules["omni"] = SimpleNamespace(ui=ui)
        with patch.dict(sys.modules, modules):
            spec = importlib.util.spec_from_file_location("revobench.skills", ROOT / "skills.py")
            panel = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(panel)
        self.clock = panel.monotonic = MagicMock(return_value=0)
        self.create = panel.Manipulation
        self.skills = panel.Skills(MagicMock(), MagicMock(), MagicMock(), MagicMock())
        self.skills.select("assembly_bench")
        self.assertTrue(panel.has_skills("assembly_bench"))
        self.assertEqual(tuple(b.text for b in self.skills.buttons.values()), Assembly.actions)

    def tick(self):
        self.clock.return_value = self.skills.next_tick
        self.assertTrue(self.skills.update())

    def test_all_orders_share_one_session_and_disable_only_finished_stations(self):
        skills = self.skills
        for order in permutations(range(3)):
            with self.subTest(order=order):
                sim = self.create.return_value = MagicMock(task=Assembly())
                for position, index in enumerate(order):
                    skills.buttons[index].clicked_fn()
                    skills.touch.select.assert_called_with(Assembly.targets[index])
                    skills.touch.bind.assert_called_with(reset=True)
                    self.assertFalse(skills.touch.combo.enabled)
                    self.assertTrue(skills.buttons[index].checked)
                    self.assertFalse(any(b.enabled for b in skills.buttons.values()))
                    self.tick()
                    sim.command.assert_called_with(index, skills.touch.bind.return_value)
                    self.tick()
                    self.assertTrue(skills.touch.combo.enabled)
                    self.assertFalse(skills.running)
                    for key, button in skills.buttons.items():
                        self.assertEqual(button.enabled, key not in sim.task.completed)
                    skills.buttons[index].clicked_fn()
                    self.assertFalse(skills.running)
                    if position < 2:
                        self.assertIs(skills.session, sim)
                        sim.close.assert_not_called()
                self.assertIn("Assembly complete", skills.status.text)
                sim.close.assert_called_once_with()
                self.assertIsNone(skills.session)
                skills.close()
                self.assertTrue(all(b.enabled for b in skills.buttons.values()))
        self.assertEqual(self.create.call_count, 6)
        self.assertEqual(skills.edits.Clear.call_count, 6)
        self.assertEqual(skills.touch.bind.call_count, 18)

    def test_exhaustion_without_verification_never_reports_success(self):
        skills = self.skills
        task = Assembly()
        task.run = lambda *_: iter(())
        sim = self.create.return_value = MagicMock(task=task)
        skills.start(2)
        # The viewer routes runtime failures to Skills.error().
        with self.assertRaisesRegex(RuntimeError, "did not pass") as error:
            self.tick()
        skills.error(error.exception)
        sim.close.assert_called_once_with()
        self.assertIn("Reset", skills.status.text)
        self.assertTrue(skills.touch.combo.enabled)
        self.assertFalse(any(b.enabled for b in skills.buttons.values()))
        skills.close()
        self.assertTrue(all(b.enabled for b in skills.buttons.values()))

    def test_manual_takeover_requires_reset_before_reusing_any_part(self):
        self.create.return_value = MagicMock(task=Assembly())
        skills = self.skills
        skills.start(0)
        self.tick()
        skills.takeover("left")
        self.assertFalse(skills.running)
        self.assertTrue(skills.touch.combo.enabled)
        self.assertFalse(any(b.enabled for b in skills.buttons.values()))
        skills.close()
        self.assertTrue(all(b.enabled for b in skills.buttons.values()))
