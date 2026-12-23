"""Scale feedback, Skills input and USD checks that also run outside Kit."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from pxr import Usd, UsdPhysics

from revobench import precision_weighing as weighing

ROOT = Path(weighing.__file__).parent


class Weighing(unittest.TestCase):
    def test_target(self):
        for value in ("1", " 37 ", "50", "100"):
            self.assertEqual(weighing.parse_grams(value), int(value))
        for value in ("", "0", "-2", "1.5", "101", "5g", "nan", "1e2"):
            with self.assertRaises(ValueError):
                weighing.parse_grams(value)

    def test_feedback(self):
        # A partly filled scoop left only 42 g. Repeat coarse once, then stop.
        self.assertEqual(weighing.next_scoop(50, 42.06), "bulk")
        self.assertEqual(weighing.next_scoop(50, 47.96), "fine")
        self.assertIsNone(weighing.next_scoop(50, 50.04))
        for bad in (51, 49.5, np.nan):
            with self.assertRaises(RuntimeError):
                weighing.next_scoop(50, bad)
        for goal in range(1, weighing.MAX_GRAMS + 1):
            actual = 0
            while (scoop := weighing.next_scoop(goal, actual - 0.03)) is not None:
                actual += weighing.BULK if scoop == "bulk" else 1
                self.assertLessEqual(actual, goal)
            self.assertEqual(actual, goal)

    def test_free_beads_and_scale(self):
        layer = Usd.Stage.Open(str(ROOT / "models/precision_weighing_physics.usdc"))
        display = Usd.Stage.Open(str(ROOT / "scenes/precision_weighing.usda"))
        beads = [p for p in layer.GetPseudoRoot().GetChildren() if p.GetName().startswith("bead_")]
        positions = display.GetPrimAtPath("/World/Beads").GetAttribute("positions").Get()
        self.assertEqual(len(beads), len(positions))
        self.assertGreaterEqual(len(beads), weighing.MAX_GRAMS)
        for i, p in enumerate(beads):
            self.assertFalse(UsdPhysics.RigidBodyAPI(p).GetKinematicEnabledAttr().Get())
            self.assertTrue(p.HasAPI(UsdPhysics.CollisionAPI))
            self.assertAlmostEqual(UsdPhysics.MassAPI(p).GetMassAttr().Get(), 0.001)
            np.testing.assert_allclose(p.GetAttribute("xformOp:translate").Get(), positions[i])
        for name in ("bulk", "fine", "pan"):
            self.assertTrue(display.GetPrimAtPath("/World/Objects/" + name))
            joint = layer.GetPrimAtPath("/Balance/" + name + "_slide")
            self.assertEqual(UsdPhysics.DriveAPI(joint, "linear").GetTargetPositionAttr().Get(), 0)
        pan = layer.GetPrimAtPath("/Balance/pan_slide")
        k = UsdPhysics.DriveAPI(pan, "linear").GetStiffnessAttr().Get()
        sensor = weighing.PrecisionWeighing.__new__(weighing.PrecisionWeighing)
        sensor.pan, sensor.tare = 0, -0.007
        self.assertAlmostEqual(sensor.net([sensor.tare - 0.05 * 9.81 / k]), 50)

    def test_panel_rejects_invalid_input_and_starts_fresh(self):
        self.exercise_panel("precision_weighing", "50", "0", "whole number", (50, 13))

    def test_bun_panel_rejects_partial_buns_and_starts_fresh(self):
        self.exercise_panel("bun_weighing", "36", "13", "Whole buns", (12, 50))

    def make_panel(self, scene):
        # Load the actual panel with only the other skills and Kit widgets stubbed.
        modules = {
            "revobench." + p.stem: MagicMock()
            for p in ROOT.glob("*.py")
            if p.stem not in ("precision_weighing", "bun_weighing", "skills", "__init__")
        }
        modules["scipy.spatial.transform"] = MagicMock()
        ui = MagicMock()
        modules["omni"] = SimpleNamespace(ui=ui)
        ui.Button.side_effect = lambda title, **kw: SimpleNamespace(text=title, **kw)
        with patch.dict(sys.modules, modules):
            spec = importlib.util.spec_from_file_location("revobench.skills", ROOT / "skills.py")
            panel = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(panel)
        skills = panel.Skills(MagicMock(), MagicMock(), MagicMock(), MagicMock())
        skills.select(scene)
        return panel, skills

    def exercise_panel(self, scene, default, invalid, message, targets):
        panel, skills = self.make_panel(scene)
        field = skills.inputs[0]
        field.model.set_value.assert_called_once_with(default)
        self.assertEqual(skills.buttons[0].text, "Execute")
        field.model.as_string = invalid
        skills.buttons[0].clicked_fn()
        panel.Manipulation.assert_not_called()
        self.assertIn(message, skills.status.text)
        sessions = []
        for n in targets:
            field.model.as_string = str(n)
            session = MagicMock()
            sessions.append(session)
            panel.Manipulation.return_value = session
            session.task.target = "pan"
            del session.task.targets
            session.task.run.return_value = iter(["Weighing"])
            session.task.result = float(n)
            if scene == "bun_weighing":
                session.task.count = (12, 24, 36, 50).index(n) + 1
                session.task.capacity = 4
            skills.buttons[0].clicked_fn()
            self.assertEqual(session.task.grams, n)
            self.assertFalse(field.enabled)
            self.assertFalse(skills.buttons[0].enabled)
            skills.advance()
            skills.next_tick = 0
            skills.update()
            self.assertTrue(field.enabled)
            self.assertTrue(skills.buttons[0].enabled)
            self.assertIn(f"{n}.0 / {n} g", skills.status.text)
            if scene == "bun_weighing":
                self.assertIs(skills.session, session)
                self.assertEqual(skills.buttons[1].enabled, n < 50)
                self.assertTrue(skills.buttons[2].enabled)
            else:
                self.assertIsNone(skills.session)
        skills.close()
        for session in sessions:
            session.close.assert_called_once()
        self.assertEqual(panel.Manipulation.call_count, 2)

    def test_bun_buttons_continue_one_session_and_ignore_target_field(self):
        panel, skills = self.make_panel("bun_weighing")
        execute, add, remove = skills.buttons.values()
        self.assertEqual([add.text, remove.text], ["Add One", "Remove One"])
        self.assertTrue(add.enabled)
        self.assertFalse(remove.enabled)
        remove.clicked_fn()
        panel.Manipulation.assert_not_called()
        field = skills.inputs[0]
        field.model.as_string = "13"
        session = panel.Manipulation.return_value
        task = session.task
        del task.targets
        task.target = "handle"
        task.capacity = 4
        task.count = 0
        for index in (1, 1, 1, 1, 2, 2, 2, 2):
            task.run.return_value = iter(["Transfer"])
            skills.buttons[index].clicked_fn()
            task.run.assert_called_with(session, index)
            self.assertTrue(skills.running)
            self.assertFalse(any(b.enabled for b in (field, execute, add, remove)))
            task.count += 1 if index == 1 else -1
            task.grams = (0, 12, 24, 36, 50)[task.count]
            task.result = float(task.grams)
            skills.advance()
            skills.next_tick = 0
            skills.update()
            self.assertIs(skills.session, session)
            self.assertIn(f"{task.count} of 4", skills.status.text)
            self.assertEqual(add.enabled, task.count < 4)
            self.assertEqual(remove.enabled, task.count > 0)
            self.assertTrue(field.enabled and execute.enabled)
            self.assertEqual(field.model.as_string, "13")
            execute.clicked_fn()
            self.assertIn("Whole buns", skills.status.text)
            session.close.assert_not_called()
        panel.Manipulation.assert_called_once()
        skills.edits.Clear.assert_called_once()
        skills.close()
        session.close.assert_called_once()
        self.assertTrue(add.enabled)
        self.assertFalse(remove.enabled)


if __name__ == "__main__":
    unittest.main()
