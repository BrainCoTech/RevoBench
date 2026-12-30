"""Offline checks for the controller interface used by run_tabletop_kit.py."""

import inspect
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from pxr import Usd, UsdUtils

from revobench.tabletop import (
    PAIRS,
    TASKS,
    concert_cello_motion,
    concert_harp_motion,
    roll_motion,
    roller_sponge_motion,
)
from revobench.tabletop.concert_harp_model import STRINGS as HARP_STRINGS
from revobench.tabletop.verify_roller_sponge import HZ, SUBSTEPS, TASK, reporting_names

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"


def make_task(scene):
    """Run the real constructor on packaged USD layers with stand-ins for PhysX tensors."""
    controller = TASKS[scene]
    stage = Usd.Stage.CreateInMemory()
    stage.GetRootLayer().subLayerPaths = [
        str(ROOT / "models" / f"{name}_physics.usdc") for name in (controller.robot, scene)
    ]
    robot = Mock()
    robot.stage = Usd.Stage.Open(str(ROOT / "scenes" / f"{scene}.usda"))
    robot.ids = np.arange(56).reshape(2, 28)
    robot.bounds = np.stack([np.full((2, 28), -3.2), np.full((2, 28), 3.2)], axis=-1)
    robot.meta.link_names = sorted(reporting_names())
    robot.meta.dof_names = range(56)
    robot.hand.get_rest_offsets.return_value = np.zeros(66)
    robot.hand.get_contact_offsets.return_value = np.full(66, 0.00025)
    body = robot.view.create_rigid_body_view.return_value
    body.count = 1
    body.prim_paths = ["/Objects/" + name for name in HARP_STRINGS]
    body.get_masses.return_value = np.array([[0.1]])
    body.get_coms.return_value = body.get_transforms.return_value = np.zeros((1, 7))
    body.get_velocities.return_value = np.zeros((1, 6))
    body.get_material_properties.return_value = np.zeros((1, 1, 3))
    robot.hand.get_material_properties = body.get_material_properties
    tool = robot.view.create_articulation_view.return_value
    tool.count = 1
    tool.shared_metatype.link_names = ("E_body_1", "E_link_blade_2")
    tool.get_dof_limits.return_value = np.array([[[0, 0.08]]])
    tool.get_masses.return_value = np.array([[0.1, 0.01]])
    tool.get_link_transforms.return_value = np.zeros((1, 2, 7))

    if scene == "proposal_21_separate_nested_cups":
        offsets = np.zeros((1, 1))
        body.get_rest_offsets.return_value = offsets
        body.set_rest_offsets.side_effect = lambda value, indices: np.copyto(offsets, value)
    if scene in {
        "proposal_03_pliers_nut", "fold_phone", "open_laptop", "sop_qc_packaging", "sop_module_repair",
    }:
        joints = [
            prim.GetName() for prim in stage.Traverse()
            if prim.GetTypeName() in ("PhysicsRevoluteJoint", "PhysicsPrismaticJoint")
            and not prim.GetPath().HasPrefix("/revotron_bimanual")
        ]
        tool.shared_metatype.dof_names = joints
        tool.max_dofs = len(joints)
        tool.get_dof_positions.return_value = np.zeros((1, len(joints)))

    if scene == TASK:
        from revobench.tabletop.verify_roller_sponge import (
            BODIES, DAMPING, FOAM, MASSES, STIFFNESS, STRIPS, STROKE,
        )

        tool.shared_metatype.link_names = BODIES[1:]
        tool.shared_metatype.fixed_base = False
        tool.max_dofs = n = len(STRIPS)
        tool.get_dof_limits.return_value = np.tile([-STROKE / 1000, 0], (1, n, 1))
        tool.get_dof_stiffnesses.return_value = np.full((1, n), STIFFNESS)
        tool.get_dof_dampings.return_value = np.full((1, n), DAMPING)
        tool.get_dof_position_targets.return_value = np.zeros((1, n))
        tool.get_dof_velocity_targets.return_value = np.zeros((1, n))
        tool.get_masses.return_value = np.array([MASSES[1:]])
        tool.get_material_properties.return_value = np.tile(FOAM, (1, 7 + 3 * n, 1))
        tool.get_link_transforms.return_value = np.zeros((1, n + 1, 7))
        tool.get_link_velocities.return_value = np.zeros((1, n + 1, 6))

    # usd-core preserves the authored PhysX schemas but cannot register them without Kit.
    def schemas(prim):
        return prim.GetMetadata("apiSchemas").GetAppliedItems()

    planners = {
        "proposal_43_roll_and_catch": roll_motion,
        TASK: roller_sponge_motion,
        "concert_harp": concert_harp_motion,
        "concert_cello": concert_cello_motion,
    }
    planner = planners.get(scene, sys.modules[controller.__module__])
    plan_result = (np.zeros((2, 28)), []) if scene == "concert_cello" else []
    if scene in {"hanzi_pen_writing", "open_laptop"}:
        plan_result = [("start", np.zeros(56))]
    physics = SimpleNamespace(BODY="/revotron_bimanual", STEP=1 / 480)
    cache = UsdUtils.StageCache.Get()
    robot.sid = cache.Insert(stage)
    try:
        with (
            patch.dict(sys.modules, {"revobench.physics": physics}),
            patch.object(Usd.Prim, "GetAppliedSchemas", schemas),
            patch.object(planner, "plan", return_value=plan_result),
        ):
            return controller(robot)
    finally:
        cache.Erase(robot.sid)


class TabletopKit(unittest.TestCase):
    def test_all_controller_interfaces(self):
        self.assertEqual(len(TASKS), 31 + 25)
        for scene in TASKS:
            with self.subTest(scene=scene):
                task = make_task(scene)
                self.assertIn(task.target, PAIRS)
                self.assertTrue(task.actions[0])
                self.assertTrue(inspect.isgenerator(task.run(task.robot, 0)))
                self.assertTrue(callable(task.show))
                self.assertTrue(callable(task.before_step))
                self.assertEqual(len(task.frames), 0)
                self.assertIsNone(task.result)
                # Some skills report a sixth column for palm loads.
                self.assertIn(task.peak.shape, ((2, 5), (2, 6)))
                np.testing.assert_array_equal(task.peak.max(axis=1), [0, 0])
                self.assertTrue(task.masses_kg)
                json.dumps(task.masses_kg, default=float, allow_nan=False)

    def test_roller_peak_from_pad_impulses(self):
        task = make_task(TASK)
        robot = task.robot
        robot.clock = 0
        robot.target = np.zeros((2, 28))
        task.plan = [("Roll", robot.target)] * 2
        robot.hand.get_link_transforms.return_value = np.zeros((1, 66, 7))

        def step(q, label):
            for _ in range(SUBSTEPS):
                task.before_step()
                robot.clock += 1

        def report(a, b, force, pad="pad"):
            head = SimpleNamespace(
                actor0=a, actor1=b,
                collider0=b.split("_")[0] if a == "pin" else pad,
                collider1=a.split("_")[0] if b == "pin" else pad,
                contact_data_offset=0, num_contact_data=1,
            )
            point = SimpleNamespace(
                impulse=(0, 0, force / HZ), normal=(0, 0, 1), separation=0, position=(0, 0, 0),
            )
            return [head], [point]

        robot.step.side_effect = step
        reports = [([], [])] * (2 * SUBSTEPS)
        reports[0] = report("left_thumb_DIP_Link", "pin", 2)
        reports[1] = report("left_thumb_DIP_Link", "pin", 4)
        reports[2] = report("left_index_DIP_Link", "pin", 1, pad="rigid")
        reports[-1] = report("pin", "right_ring_DIP_Link", 3)
        robot.sim.get_contact_report.side_effect = reports
        with patch("revobench.tabletop.roller_sponge.decode", lambda a, c: (a, c, c == "pad")):
            task.step()
            task.step()
        expected = np.zeros((2, 5))
        expected[0, 0], expected[1, 3] = 6 / SUBSTEPS, 3 / SUBSTEPS
        np.testing.assert_allclose(task.peak, expected)
        self.assertEqual(task.trace()["masses"], task.masses_kg)
