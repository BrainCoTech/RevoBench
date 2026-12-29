"""Geometry, load and trajectory checks for the two laboratory skills."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

with patch.dict(sys.modules, {"revobench.physics": MagicMock(STEP=1 / 480)}):
    from revobench.insertion import InsertPipette
    from revobench.pipette import Pipette


ROOT = Path(__file__).resolve().parents[1] / "src/revobench"


class PipetteInsertionTests(unittest.TestCase):
    def setUp(self):
        task = self.task = InsertPipette.__new__(InsertPipette)
        task.grip = MagicMock()
        task.clearance = MagicMock()
        task.motion = MagicMock()
        task.flask = MagicMock()
        task.tool = MagicMock()
        task.checking = True
        task.fingers = np.arange(9).reshape(3, 3)
        self.contact = np.zeros((1, 10, 3))
        self.contact[0, [2, 5, 8], 0] = 0.4
        task.grip.get_contact_force_matrix.return_value = self.contact
        task.clearance.get_contact_force_matrix.return_value = np.zeros((5, 9, 3))
        task.flask.get_transforms.return_value = np.array([[-0.08, 0.55, 0.8225, 0, 0, 0, 1]])
        self.place_tip()

    def place_tip(self, depth=0.05, offset=0, tilt=0):
        tip = [-0.08 + offset, 0.55, 0.8225 + 0.1358 - depth]
        rotation = Rotation.from_euler("y", tilt - 90, degrees=True)
        self.task.tool.get_transforms.return_value = np.array([[*tip, *rotation.as_quat()]])

    def test_checks_the_measured_mouth_and_three_finger_support(self):
        self.task.before_step()
        self.task.motion.before_step.assert_called_once()
        self.task.flask.get_transforms.return_value[0, 0] += 0.012
        with self.assertRaisesRegex(RuntimeError, "missed opening"):
            self.task.before_step()
        self.task.flask.get_transforms.return_value[0, 0] -= 0.012
        self.contact[0, 5] = 0
        with self.assertRaisesRegex(RuntimeError, "slipped"):
            self.task.before_step()

    def test_rejects_contact_with_wall_even_before_checking_fit(self):
        self.task.checking = False
        self.contact[0, -1, 1] = 0.001
        with self.assertRaisesRegex(RuntimeError, "obstructed"):
            self.task.before_step()

    def test_rejects_hovering_end(self):
        self.place_tip(depth=-0.001)
        with self.assertRaisesRegex(RuntimeError, "missed opening"):
            self.task.before_step()

    def test_rejects_shallow_or_excessive_insertion(self):
        for depth in (0.0399, 0.0601):
            with self.subTest(depth=depth), self.assertRaisesRegex(RuntimeError, "missed opening"):
                self.place_tip(depth=depth)
                self.task.before_step()

    def test_tilted_shaft_must_clear_lip_even_if_tip_is_inside(self):
        self.place_tip(offset=0.009, tilt=8)
        with self.assertRaisesRegex(RuntimeError, "missed opening"):
            self.task.before_step()


class DockTests(unittest.TestCase):
    def setUp(self):
        task = self.task = Pipette.__new__(Pipette)
        task.rigid = [MagicMock()]
        task.motion = MagicMock()
        task.before_step = MagicMock()
        task.carry = lambda *args: ()
        task.pose = lambda i=0: np.array([0.3, 0.51, 0.8225 if i else 0.9245, 0, 0, 0, 1])
        task.grip = lambda: 0
        sim = self.sim = MagicMock()
        sim.home = sim.target = np.zeros((2, 28))
        sim.palms.return_value = np.zeros((2, 4, 4))
        sim.shift.return_value = sim.target
        sim.move.side_effect = lambda q, ticks, label: [label] * ticks

    def test_moving_in_stand_is_not_a_success(self):
        self.task.rigid[0].get_velocities.return_value = np.array([[0, 0, 0, 0.0051, 0, 0]])
        with self.assertRaisesRegex(RuntimeError, "not seated"):
            list(self.task.run(self.sim, 2))
        self.task.motion.verify.assert_not_called()

    def test_seat_requires_four_consecutive_quiet_readings(self):
        self.task.rigid[0].get_velocities.side_effect = [[s] for s in (0, 0, 0.006, 0, 0, 0, 0)]
        labels = list(self.task.run(self.sim, 2))
        self.assertEqual(labels.count("Checking stand"), 7)
        self.task.motion.verify.assert_called_once()


def solid(prim, cache):
    """World-space vertices in mm and signed volume in cubic millimetres."""
    matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
    mesh = UsdGeom.Mesh(prim)
    points = np.array(mesh.GetPointsAttr().Get(), float)
    points = 1000 * (points @ matrix[:3, :3] + matrix[3, :3])
    faces = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    a, b, c = (points - points.mean(axis=0))[faces].transpose(1, 0, 2)
    return points, np.einsum("ij,ij", a, np.cross(b, c)) / 6


class LaboratoryAssets(unittest.TestCase):
    def test_hollow_parts_have_matching_physical_sectors_and_realistic_masses(self):
        for scene in ("sop_lab_pipetting", "insert_pipette"):
            visual = Usd.Stage.Open(str(ROOT / "scenes" / (scene + ".usda")))
            physics = Usd.Stage.Open(str(ROOT / "models" / (scene + "_physics.usdc")))
            cache = UsdGeom.XformCache()
            for body in physics.Traverse():
                if not body.HasAPI(UsdPhysics.RigidBodyAPI) or body.GetName() == "Table":
                    continue
                path = str(body.GetPath())
                name, *child = path[1:].split("/")
                fixed = name in ("Stand", "Rest0", "Rest2")
                self.assertEqual(UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get(), fixed)
                model = "/".join(("/World/Objects", name, "Housing" if fixed else "Model", *child))
                display = visual.GetPrimAtPath(model)
                self.assertTrue(display, model)
                colliders = {p.GetName(): p for p in body.GetChildren() if p.IsA(UsdGeom.Mesh)}
                volume = 0
                if fixed:
                    pad = body.GetChild("box0")
                    volume += 1e9 * abs(np.linalg.det(cache.GetLocalToWorldTransform(pad)))
                for mesh in display.GetChildren():
                    if not mesh.IsA(UsdGeom.Mesh):
                        continue
                    key = mesh.GetName()
                    with self.subTest(body=path, mesh=key):
                        points, size = solid(mesh, cache)
                        parts = [key] if key in colliders else [
                            k for k in colliders if k.startswith(key + "_")
                        ]
                        self.assertTrue(parts)
                        cells = []
                        for part in parts:
                            p = colliders.pop(part)
                            self.assertTrue(p.HasAPI(UsdPhysics.CollisionAPI))
                            self.assertEqual(p.GetAttribute("physxCollision:restOffset").Get(), 0)
                            vertices, v = solid(p, cache)
                            self.assertAlmostEqual(ConvexHull(vertices).volume / v, 1, places=4)
                            cells.append((vertices, v))
                        vertices = np.vstack([p for p, _ in cells])
                        self.assertLess(cKDTree(vertices).query(points)[0].max(), 0.0001)
                        np.testing.assert_allclose(
                            [vertices.min(0), vertices.max(0)], [points.min(0), points.max(0)],
                            atol=0.0001,
                        )
                        self.assertAlmostEqual(sum(v for _, v in cells) / size, 1, places=4)
                        if key == "tip_liquid":
                            self.assertAlmostEqual(size, 200, delta=0.1)
                        if key == "liquid":
                            self.assertAlmostEqual(size / 1000, 34.893, places=3)
                        volume += size
                self.assertFalse(colliders)
                api = UsdPhysics.MassAPI(body)
                self.assertGreater(min(api.GetDiagonalInertiaAttr().Get()), 0)
                grams = api.GetMassAttr().Get() * 1000
                self.assertTrue(0.3 < grams / (volume / 1000) < 3, path)
                if name == "glassware":
                    self.assertAlmostEqual(grams, 378.66, delta=0.1)

    def test_rigid_palm_has_no_negative_rest_offset(self):
        stage = Usd.Stage.Open(str(ROOT / "models/sop_lab_revotron_physics.usdc"))
        palm = stage.GetPrimAtPath("/revotron_bimanual/right_hand_base_link")
        shapes = [p for p in Usd.PrimRange(palm) if p.HasAPI(UsdPhysics.CollisionAPI)]
        self.assertTrue(shapes)
        for p in shapes:
            self.assertEqual(p.GetAttribute("physxCollision:restOffset").Get(), 0)
