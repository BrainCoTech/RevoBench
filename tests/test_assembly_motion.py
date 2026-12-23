"""Offline tests for the MT and PhysX boundaries. No Kit, trials or motion playback."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from revobench.assembly_bench import AssemblyBench
from revobench.assembly_motion import MAX_CHANGE


class AssemblySensors(unittest.TestCase):
    def setUp(self):
        self.task = object.__new__(AssemblyBench)
        self.task.side = self.task.index = 0
        self.task.parts = ["nut", "gear60", "gear40", "gear20", "plug"]
        self.task.completed = set()
        self.task.trace = []
        self.task.wrists = [0, 1]
        self.task.sensor = Mock()

    def test_reject_wrong_target_on_inactive_hand(self):
        self.task.sensor.surfaces = {
            "left": SimpleNamespace(target="nut"),
            "right": SimpleNamespace(target="plug"),
        }
        with self.assertRaisesRegex(RuntimeError, "matching assembly"):
            self.task._calibration(None)

    def test_only_contacts_near_the_rotated_pad_contribute(self):
        task = self.task
        task.pad_points = [(i, np.array([[0.01, 0, 0]])) for i in range(3)]
        links = np.tile(
            [0.2, 0.5, 0.9, *Rotation.from_euler("z", 90, degrees=True).as_quat()], (3, 1)
        )
        points = links[:, :3] + np.array([[0, 0.01, 0], [0.01, 0, 0], [0, 0.015, 0]])
        result = (np.array([[1], [2], [3]]), points, None, None, [[2, 0, 1]], [[0, 0, 2]])
        task.contact = [Mock()]
        task.contact[0].get_contact_data.return_value = tuple(np.asarray(x) for x in result)
        with patch.dict(sys.modules, {"revobench.physics": SimpleNamespace(STEP=1 / 480)}):
            total, nearby = task._forces(links)
        np.testing.assert_equal(total, [3, 0, 3])
        np.testing.assert_equal(nearby, [1, 0, 3])

    def test_precommand_sampling_and_inactive_hand(self):
        task = self.task
        ordered = []
        sim = Mock()
        sim.show.side_effect = lambda: ordered.append("show")
        sim.hand.get_link_transforms.return_value = np.zeros((1, 2, 7))
        sim.hand.get_dof_positions.return_value = np.arange(56)[None]
        sim.ids = np.arange(56).reshape(2, 28)
        sim.bounds = np.tile([-1.0, 1.0], (2, 28, 1))
        sim.target = np.zeros((2, 28))
        sim.step.side_effect = lambda *args: ordered.append("step")
        task.poses = lambda: np.zeros((5, 7))
        task._forces = lambda links: (np.zeros(3), np.zeros(3))
        task.sensor.pressure.side_effect = lambda: (
            ordered.append("mt") or {"left": np.ones(451), "right": np.zeros(451)}
        )
        task.observe = lambda *args: ordered.append("record")
        task._step(sim, 3, "test", lambda pose, mt: np.ones(28))
        self.assertEqual(ordered, ["show", "mt", "record", "step"])
        np.testing.assert_equal(task.trace[0]["state"], np.arange(28))
        sent, _ = sim.step.call_args.args
        np.testing.assert_allclose(sent[0], MAX_CHANGE)
        np.testing.assert_equal(sent[1], 0)
        task.sensor.pressure.side_effect = lambda: {"left": np.ones(451), "right": np.zeros(450)}
        with self.assertRaisesRegex(ValueError, "451"):
            task._step(sim, 3, "test", None)
        sim.step.assert_called_once()

    def test_submillimetre_drift_can_still_invalidate_thread_lead(self):
        task = self.task
        task.completed = {0}
        task.released = {0: np.array([0.0, 0.0, 0.86])}
        task.results = {
            "nut": {
                "passed": True,
                "from_roll_start": {"lead_error_mm": 0.2},
                "from_frame_1278": {"lead_error_mm": 0.9},
            }
        }
        poses = np.zeros((5, 7))
        poses[0, 2] = 0.8598
        with self.assertRaisesRegex(RuntimeError, "lead"):
            task._check_previous(poses)
        self.assertFalse(task.results["nut"]["passed"])


class AssemblyCalibration(unittest.TestCase):
    def setUp(self):
        import json

        from revobench.assembly_bench import PARAMETERS
        from revobench.assembly_motion import FingerRoll

        parameters = json.loads(PARAMETERS.read_text())
        self.roll = FingerRoll(parameters["roll"], parameters["weights"])

    def test_roll_responds_to_correct_pad_without_palm_or_arm_motion(self):
        stroke = self.roll
        for count in (0, 15, 31):
            stroke.plan(stroke.rest, count, np.pi / 6)
            quiet = stroke.command(18, np.zeros(451))
            for channel, active in [(73, slice(7, 12)), (161, slice(12, 16)), (380, None)]:
                pressure = np.zeros(451)
                pressure[channel] = 0.25
                change = stroke.command(18, pressure) - quiet
                if active is not None:
                    self.assertGreater(np.linalg.norm(change[active]), 1e-5)
                    change[active] = 0
                np.testing.assert_array_equal(change, 0)
            np.testing.assert_allclose(stroke.path[:, :7], np.tile(stroke.rest[:7], (46, 1)))
            np.testing.assert_allclose(stroke.path[[0, -1]], np.tile(stroke.rest, (2, 1)))

    def test_right_thumb_relief_uses_mt_scale(self):
        from revobench.assembly_motion import carry_residual

        relaxed = np.zeros(28)
        loaded = relaxed.copy()
        for q, mt in ((relaxed, 0.1), (loaded, 0.6)):
            carry_residual(q, [0.01, 0, 0.01, 0], 200, mt)
        self.assertLess(loaded[9], relaxed[9])

    def test_gear_release_compensates_for_tilt_in_world_frame(self):
        from revobench.assembly_bench import gear_release_offset

        for roll, pitch, start, end in (
            (0.0, 0.0, (0.0, -0.0005), (0.0, -0.0005)),
            (-0.15, 1.02, (-0.00015, 0.0005), (-0.00015, 0.0005)),
            (0.67, -0.49, (0.00035, 0.0001), (0.00035, -0.00045)),
        ):
            axis = Rotation.from_euler("xyz", [roll, pitch, 0.0], degrees=True).as_matrix()[:, 2]
            np.testing.assert_allclose(gear_release_offset(axis, 0), start)
            np.testing.assert_allclose(gear_release_offset(axis, 49), np.mean([start, end], axis=0))
            np.testing.assert_allclose(gear_release_offset(axis, 74), end)
