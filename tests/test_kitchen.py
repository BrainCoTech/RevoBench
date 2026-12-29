"""Geometry and uninterrupted joint commands for the kitchen skill."""

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pxr import Usd
from scipy.spatial.transform import Rotation

from revobench.kitchen import FOODS, GRASP, PHASES, RELEASE, Kitchen, in_bowl, plan

MODELS = Path(__file__).resolve().parents[1] / "src/revobench/models"


class KitchenBowl(unittest.TestCase):
    def setUp(self):
        self.orientation = Rotation.from_euler("xyz", [0.2, -0.3, 0.78])
        self.bowl = np.r_[[0.2, 0.48, 0.82], self.orientation.as_quat()]
        self.mesh = np.array([[-10, -8, -6], [10, 8, 6], [-10, 8, 6], [10, -8, -6]])

    def check_pose(self, xyz, speed=0, spin=0, mesh=None):
        center = self.bowl[:3] + self.orientation.apply(np.asarray(xyz) / 1000)
        return in_bowl(
            np.r_[center, self.bowl[3:]],
            self.bowl,
            self.mesh if mesh is None else mesh,
            np.array([speed, 0, 0, 0, 0, spin]),
        )

    def test_actual_food_shapes_in_a_moving_frame(self):
        scene = Usd.Stage.Open(str(MODELS / "kitchen.usdc"))
        for name in FOODS:
            body = scene.GetPrimAtPath("/World/Objects/" + name)
            vertices = np.asarray(body.GetChildren()[0].GetAttribute("points").Get())
            with self.subTest(food=name):
                self.assertTrue(self.check_pose([0, 0, 25], mesh=vertices))
                self.assertFalse(self.check_pose([85, 0, 25], mesh=vertices))

    def test_floor_rim_and_curved_wall(self):
        self.assertTrue(self.check_pose([0, 0, 15]))
        self.assertFalse(self.check_pose([0, 0, 14]))
        self.assertFalse(self.check_pose([0, 0, 60]))
        self.assertTrue(self.check_pose([45, 0, 45]))
        self.assertFalse(self.check_pose([45, 0, 16]))

    def test_food_must_have_settled(self):
        self.assertFalse(self.check_pose([0, 0, 25], speed=0.03))
        self.assertFalse(self.check_pose([0, 0, 25], spin=0.6))
        self.assertFalse(self.check_pose([0, 0, 25], speed=np.nan))


class KitchenMotion(unittest.TestCase):
    def test_joint_targets_only(self):
        stage = Usd.Stage.Open(str(MODELS / "kitchen_motion.usdc"))
        motion = stage.GetDefaultPrim()
        self.assertEqual(list(stage.Traverse()), [motion])
        self.assertEqual([a.GetName() for a in motion.GetAuthoredAttributes()], ["jointTargetsRad"])
        self.assertFalse(motion.GetAppliedSchemas())

    def test_single_continuous_action(self):
        self.assertEqual(Kitchen.actions, ("Serve from Wok",))
        self.assertEqual(Kitchen.target, "Wok + spatula")
        sim = SimpleNamespace(bounds=np.tile([-np.pi, np.pi], (2, 28, 1)))
        steps = plan(sim)
        q = np.stack([row for _, row in steps])
        self.assertEqual(q.shape, (PHASES[-1][0], 2, 28))
        self.assertTrue(np.isfinite(q).all())
        self.assertLessEqual(abs(np.diff(q, axis=0)).max() * 60, 2)
        labels = [label for _, label in PHASES]
        pours = [i for i, label in enumerate(labels) if label.startswith("Tipping")]
        self.assertEqual(len(pours), 3)
        for i in pours[:-1]:
            self.assertTrue(labels[i + 1].startswith("Returning"))
        self.assertLess(np.ptp(q[GRASP:RELEASE, 0], axis=0).max(), 1e-8)
        self.assertGreater(np.linalg.norm(q[GRASP:RELEASE, 1] - q[0, 1], axis=1).min(), 1)
        self.assertEqual(labels[-1], "Checking bowl")
        np.testing.assert_allclose(q[-1], q[0], atol=0.0001)


if __name__ == "__main__":
    unittest.main()
