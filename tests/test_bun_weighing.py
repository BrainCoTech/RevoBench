"""Check the spring tongs and the acceptance conditions without starting Isaac Sim."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

with patch.dict(
    sys.modules,
    {
        name: MagicMock()
        for name in ("revobench.physics", "revobench.pipette", "scipy.spatial.transform")
    },
):
    from revobench.bun_weighing import TARGETS, BunWeighing

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"


class Buns(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layer = Usd.Stage.Open(str(ROOT / "models/bun_weighing_physics.usdc"))

    def test_whole_buns_on_tared_pan(self):
        display = Usd.Stage.Open(str(ROOT / "scenes/bun_weighing.usda"))
        total = 0
        for i, goal in enumerate(TARGETS, 1):
            path = f"/bun_{i}"
            bun = self.layer.GetPrimAtPath(path)
            self.assertTrue(bun.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertFalse(UsdPhysics.RigidBodyAPI(bun).GetKinematicEnabledAttr().Get())
            self.assertTrue(bun.GetChild("bun").HasAPI(UsdPhysics.CollisionAPI))
            obj = display.GetPrimAtPath("/World/Objects" + path)
            self.assertEqual(
                obj.GetAttribute("xformOp:translate").Get(),
                bun.GetAttribute("xformOp:translate").Get(),
            )
            total += 1000 * UsdPhysics.MassAPI(bun).GetMassAttr().Get()
            self.assertAlmostEqual(total, goal, places=4)
            self.assertEqual(BunWeighing.parse_grams(f" {goal} "), goal)
        for text in ("", "0", "13", "35", "36.1", "51", "-12", "12g"):
            with self.assertRaises(ValueError):
                BunWeighing.parse_grams(text)
        pan = self.layer.GetPrimAtPath("/Balance/pan_slide")
        k = UsdPhysics.DriveAPI(pan, "linear").GetStiffnessAttr().Get()
        scale = BunWeighing.__new__(BunWeighing)
        scale.pan, scale.tare = 0, -0.007
        self.assertAlmostEqual(scale.net([scale.tare - 0.036 * 9.81 / k]), 36)

    def test_pan_and_filtered_display_follow_the_load_cell(self):
        sim = MagicMock()
        sim.stage = Usd.Stage.Open(str(ROOT / "scenes/bun_weighing.usda"))
        sim.stage.SetEditTarget(sim.stage.GetSessionLayer())
        balance, tongs = MagicMock(), MagicMock()
        balance.shared_metatype.dof_names = ["pan_slide"]
        tongs.shared_metatype.fixed_base = False
        sim.view.create_articulation_view.side_effect = [balance, tongs]
        buns = sim.view.create_rigid_body_view.return_value
        buns.prim_paths = [f"/bun_{i}" for i in range(1, 5)]
        buns.get_transforms.return_value = np.zeros((4, 7))
        task = BunWeighing(sim)
        task.tare = -0.007
        offset = task.tare - 0.036 * 9.81 / 120
        balance.get_dof_positions.return_value = np.array([[offset]])
        self.assertAlmostEqual(task.sample(), 36)
        self.assertAlmostEqual(task.indicated, 0.14 * 36)
        task.show()
        np.testing.assert_allclose(task.pan_attr.Get() - task.pan_rest, [0, 0, offset])
        # The first filtered reading rounds to 5 g, with two leading blanks.
        for digit, lit in zip(task.segments, ("", "", "02356")):
            self.assertEqual(
                "".join(str(i) for i, attr in enumerate(digit) if attr.Get() == "inherited"),
                lit,
            )

    def test_passive_free_tongs(self):
        handle = self.layer.GetPrimAtPath("/Tongs/handle")
        self.assertTrue(handle.HasAPI(UsdPhysics.ArticulationRootAPI))
        self.assertTrue(handle.GetAttribute("physxArticulation:enabledSelfCollisions").Get())
        joints = [UsdPhysics.Joint(p) for p in self.layer.Traverse() if p.IsA(UsdPhysics.Joint)]
        for j in joints:
            bodies = j.GetBody0Rel().GetTargets() + j.GetBody1Rel().GetTargets()
            self.assertFalse(any(str(p).startswith("/bun_") for p in bodies))
            if any(str(p).startswith("/Tongs/") for p in bodies):
                self.assertEqual(len(bodies), 2)
                self.assertTrue(all(str(p).startswith("/Tongs/") for p in bodies))
                self.assertFalse(j.GetPrim().IsA(UsdPhysics.FixedJoint))
        for sign, side in ((-1, "left"), (1, "right")):
            joint = UsdPhysics.RevoluteJoint.Get(self.layer, f"/Tongs/{side}_pin")
            self.assertEqual(joint.GetAxisAttr().Get(), "Y")
            self.assertEqual(joint.GetBody0Rel().GetTargets(), [handle.GetPath()])
            self.assertEqual(str(joint.GetBody1Rel().GetTargets()[0]), f"/Tongs/{side}")
            limits = [joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()]
            self.assertEqual(limits, sorted([0, sign * 17]))
            drive = UsdPhysics.DriveAPI(joint.GetPrim(), "angular")
            self.assertLess(sign * drive.GetTargetPositionAttr().Get(), 0)
            self.assertGreater(drive.GetStiffnessAttr().Get(), 0)
            self.assertGreater(drive.GetDampingAttr().Get(), 0)
        press = UsdPhysics.PrismaticJoint.Get(self.layer, "/Tongs/stroke")
        self.assertAlmostEqual(press.GetLowerLimitAttr().Get(), -0.01)
        drive = UsdPhysics.DriveAPI(press.GetPrim(), "linear")
        self.assertEqual(drive.GetTargetPositionAttr().Get(), 0)
        self.assertGreater(drive.GetStiffnessAttr().Get(), 0)

    def test_tool_surfaces_match_the_moving_colliders(self):
        scene = Usd.Stage.Open(str(ROOT / "scenes/bun_weighing.usda"))
        cache = UsdGeom.XformCache()

        def shapes(root):
            return {
                p.GetPath().MakeRelativePath(root.GetPath()): p
                for p in Usd.PrimRange(root)
                if p.IsA(UsdGeom.Gprim)
            }

        for link, model in (
            ("handle", "handle"),
            ("press", "thumb_press"),
            ("left", "left_jaw"),
            ("right", "right_jaw"),
        ):
            bodies = shapes(self.layer.GetPrimAtPath("/Tongs/" + link))
            visible = shapes(scene.GetPrimAtPath("/World/Objects/" + model))
            self.assertTrue(bodies)
            self.assertEqual(bodies.keys(), visible.keys())
            for path, body in bodies.items():
                with self.subTest(link=link, shape=path):
                    part = visible[path]
                    self.assertTrue(body.HasAPI(UsdPhysics.CollisionAPI))
                    self.assertEqual(body.GetTypeName(), part.GetTypeName())
                    np.testing.assert_array_equal(
                        cache.GetLocalToWorldTransform(body), cache.GetLocalToWorldTransform(part)
                    )
                    for attr in (
                        "points",
                        "faceVertexCounts",
                        "faceVertexIndices",
                        "size",
                        "radius",
                    ):
                        if body.HasAttribute(attr):
                            np.testing.assert_array_equal(
                                body.GetAttribute(attr).Get(), part.GetAttribute(attr).Get()
                            )

    def test_no_step_past_empty_or_full(self):
        task = BunWeighing.__new__(BunWeighing)
        for count, index in ((0, 2), (4, 1)):
            task.count = count
            with self.assertRaises(ValueError):
                next(task.run(None, index))
            self.assertEqual(task.count, count)

    def test_mass_alone_cannot_pass(self):
        task = BunWeighing.__new__(BunWeighing)
        xyz = np.zeros((4, 3))
        task.positions = lambda: xyz
        task.tray = xyz[:, :2].copy()
        # Columns represent the two jaws, pan and fixed base (including the tray).
        forces = np.zeros((4, 4))
        task.support = lambda: forces
        forces[:, 3] = 0.12
        task.check(0, 0.0)
        with self.assertRaises(RuntimeError):
            task.check(0, 50.0)
        forces[0, 3] = 0
        with self.assertRaises(RuntimeError):
            task.check(0, 0.0)
        for count, goal in enumerate(TARGETS, 1):
            forces[:] = 0
            forces[:count, 2] = 0.12
            forces[count:, 3] = 0.12
            task.check(count, goal)
            for bad in (goal - 0.26, goal + 0.3, np.nan):
                with self.assertRaises(RuntimeError):
                    task.check(count, bad)
            for col, load in enumerate((0.05, 0.05, 0, 0.05)):
                old = forces[0, col]
                forces[0, col] = load
                with self.assertRaises(RuntimeError):
                    task.check(count, goal)
                forces[0, col] = old
            if count < 4:
                xyz[-1, 0] = 0.14
                with self.assertRaises(RuntimeError):
                    task.check(count, goal)
                xyz[-1, 0] = 0
                forces[[0, -1]] = forces[[-1, 0]]
                with self.assertRaises(RuntimeError):
                    task.check(count, goal)


class BunPanel(unittest.TestCase):
    def make_panel(self):
        # Load the actual panel with only the other skills and Kit widgets stubbed.
        modules = {
            "revobench." + p.stem: MagicMock()
            for p in ROOT.glob("*.py")
            if p.stem not in ("bun_weighing", "skills", "__init__")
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
        skills.select("bun_weighing")
        return panel, skills

    def test_bun_panel_rejects_partial_buns_and_starts_fresh(self):
        panel, skills = self.make_panel()
        field = skills.inputs[0]
        field.model.set_value.assert_called_once_with("36")
        self.assertEqual(skills.buttons[0].text, "Execute")
        field.model.as_string = "13"
        skills.buttons[0].clicked_fn()
        panel.Manipulation.assert_not_called()
        self.assertIn("Whole buns", skills.status.text)
        sessions = []
        for n in (12, 50):
            field.model.as_string = str(n)
            session = MagicMock()
            sessions.append(session)
            panel.Manipulation.return_value = session
            session.task.target = "pan"
            del session.task.targets
            session.task.run.return_value = iter(["Weighing"])
            session.task.result = float(n)
            session.task.count = TARGETS.index(n) + 1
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
            self.assertIs(skills.session, session)
            self.assertEqual(skills.buttons[1].enabled, n < 50)
            self.assertTrue(skills.buttons[2].enabled)
        skills.close()
        for session in sessions:
            session.close.assert_called_once()
        self.assertEqual(panel.Manipulation.call_count, 2)

    def test_bun_buttons_continue_one_session_and_ignore_target_field(self):
        panel, skills = self.make_panel()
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
