"""Check arm posture and fixture placement against the bundled USD assets without Kit."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from revobench.motion import forward

KIT = ("carb", "omni", "omni.physx", "omni.physics", "omni.physx.bindings._physx")
with patch.dict(sys.modules, {name: MagicMock() for name in KIT}):
    from revobench.bucket import path
    from revobench.folder_store_pen import FolderStorePen
    from revobench.insertion import InsertPipette
    from revobench.open_book import GRIP, READING, TOUCH, OpenBook
    from revobench.physics import BODY, Manipulation, joint_names

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"


def robot():
    """Use the same arm frames, joint limits and palm transforms as the controller."""
    stage = Usd.Stage.Open(str(ROOT / "models/revotron_physics.usdc"))
    root = stage.GetPrimAtPath(BODY)
    cache = UsdGeom.XformCache()

    def world(name):
        return np.asarray(cache.GetLocalToWorldTransform(root.GetChild(name))).T

    sim = Manipulation.__new__(Manipulation)
    joints = root.GetChild("joints")
    attrs = ("physics:lowerLimit", "physics:upperLimit", "drive:angular:physics:targetPosition")
    values = np.deg2rad(
        [
            [joints.GetChild(joint).GetAttribute(attr).Get() for attr in attrs]
            for side in ("left", "right")
            for joint in joint_names(side)
        ]
    ).reshape(2, 28, 3)
    sim.home, sim.bounds = values[:, :, 2], values[:, :, :2]
    sim.target = sim.home.copy()

    def step(q, label):
        sim.target = q
        return label

    sim.step = step
    sim.arms = []
    for side, suffix, sign in (("left", "L", 1), ("right", "R", -1)):
        links = np.array([world(f"Link{i}_{suffix}") for i in range(1, 8)])
        palm = np.linalg.inv(links[-1]) @ world(side + "_hand_base_link")
        links[1:] = np.linalg.inv(links[:-1]) @ links[1:]
        axes = np.zeros((7, 3))
        axes[:, 2] = (sign, 1, sign, 1, sign, 1, sign)
        sim.arms.append((links, axes, palm))
    return sim


def elbow_drop(sim, side, q):
    links, axes, _ = sim.arms[side]
    arm = forward(links, axes, q[:7] - sim.home[side, :7])
    return arm[1, 2, 3] - arm[3, 2, 3]


class ArmPosture(unittest.TestCase):
    def test_bucket_elbow_stays_below_shoulder_throughout_carry(self):
        sim = robot()
        poses, ticks, _ = zip(*path(sim))
        times = np.cumsum([0, *ticks])
        commands = PchipInterpolator(times, np.stack([sim.home, *poses]))(np.arange(times[-1] + 1))
        right = commands[:, 1, :7]
        self.assertLessEqual(np.abs(np.diff(right, axis=0)).max() * 60, 1.2)
        self.assertGreater(min(elbow_drop(sim, 1, q) for q in right), 0.05)

    def test_folder_wrist_rolls_from_low_inward_entry(self):
        sim = robot()
        task = FolderStorePen.__new__(FolderStorePen)
        for opening in (True, False):
            entry = None
            sweep = []
            for label in task.swing(sim, opening):
                palm = sim.palms(sim.target)[0]
                if label == "Under cover":
                    entry = palm[:3, :3]
                    self.assertLess(palm[2, 3], 0.93)
                    self.assertGreater(-palm[0, 1], 0.55)
                elif label in ("Opening", "Closing"):
                    self.assertGreater(elbow_drop(sim, 0, sim.target[0]), 0.15)
                    sweep.append(palm[:3, :3])
                elif sweep:
                    break
            self.assertIsNotNone(entry)
            self.assertTrue(sweep)
            turn = Rotation.from_matrix(sweep[-1] @ entry.T)
            self.assertGreater(turn.magnitude(), np.deg2rad(25))

    def test_pipette_pickup_faces_inward(self):
        sim = robot()
        sim.set_hand_friction = MagicMock()
        task = InsertPipette.__new__(InsertPipette)
        for label in task.run(sim, 0):
            self.assertGreater(elbow_drop(sim, 0, sim.target[0]), 0.15)
            if label == "Holding":
                # The thumb side of the left palm faces the table centre and slightly up.
                inward, _, up = -sim.palms(sim.target)[0, :3, 1]
                self.assertGreater(inward, 0.75)
                self.assertGreater(up, 0)
                return
        self.fail("Missing pipette grasp")

    def test_pipette_and_cradle_match_their_colliders(self):
        display = Usd.Stage.Open(str(ROOT / "scenes/insert_pipette.usda"))
        physics = Usd.Stage.Open(str(ROOT / "models/insert_pipette_physics.usdc"))
        cache = UsdGeom.XformCache()
        for prim in physics.Traverse():
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                name = prim.GetPath().GetPrefixes()[0].name
                self.assertTrue(name == "Table" or display.GetPrimAtPath("/World/Objects/" + name))
        for name in ("pipette", "Stand", "Rest0", "Rest2"):
            visual = display.GetPrimAtPath("/World/Objects/" + name)
            body = physics.GetPrimAtPath("/" + name)
            if name == "pipette":
                self.assertTrue(body.HasAPI(UsdPhysics.RigidBodyAPI))
                self.assertFalse(UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get())
                # The tip rests outboard and the thicker grip faces the centre of the table.
                self.assertGreater(cache.GetLocalToWorldTransform(body)[0][0], 0.99)
            else:
                body = body.GetChild("box0")
                self.assertTrue(body.HasAPI(UsdPhysics.CollisionAPI))
                self.assertEqual(
                    UsdGeom.Cube(body).GetSizeAttr().Get(), UsdGeom.Cube(visual).GetSizeAttr().Get()
                )
            np.testing.assert_allclose(
                cache.GetLocalToWorldTransform(visual),
                cache.GetLocalToWorldTransform(body),
                atol=1e-7,
            )

    def test_set_down_ends_beside_book_and_flows_into_hook(self):
        sim = robot()
        task = OpenBook.__new__(OpenBook)
        task.palms = sim.palms(TOUCH)[:, :3, 3]
        task.local = task.palms - [0, 0.419, 0.905]
        task.local[:, 0] += [0.075, -0.075]
        task.poses = lambda: np.array([[*READING[:2], 0.92]])
        task.held = lambda: True
        sim.target = task.hands(sim, [*READING[:2], 0.92], 0, GRIP)

        released = None
        for label in task.place(sim):
            palms = sim.palms(sim.target)[:, :3, 3]
            if label == "Releasing":
                released = palms
            elif released is not None:
                self.assertLess(np.linalg.norm(palms - released, axis=1).max(), 0.08)
        self.assertIsNotNone(released)
        ready = sim.palms(sim.target)[:, :3, 3]
        self.assertTrue(np.all(ready[:, 2] > released[:, 2]))

        task.poses = lambda: np.array([[*READING, 0, 0, 0, 1]])
        task.settled = lambda opened: not opened
        for label in task.open(sim):
            right = sim.palms(sim.target)[1]
            self.assertLess(right[2, 3], ready[1, 2] + 0.01)
            if label == "Hooking":
                self.assertGreater(elbow_drop(sim, 1, sim.target[1]), 0.08)
                self.assertGreater(right[1, 1], 0.5)
                return
        self.fail("Missing cover hook")
