"""Exercise the live pen controller and its checkpoint without starting Kit."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np


def load_controller():
    path = Path(__file__).resolve().parents[1] / "src/revobench/penspin.py"
    spec = importlib.util.spec_from_file_location("revobench.penspin", path)
    module = importlib.util.module_from_spec(spec)
    physics = SimpleNamespace(Physics=object, show_pose=None)
    with patch.dict(sys.modules, {"revobench.physics": physics}):
        spec.loader.exec_module(module)
    return module


spin = load_controller()


class PenSpinTest(unittest.TestCase):
    def setUp(self):
        self.session = s = spin.PenSpin.__new__(spin.PenSpin)
        s.policy = spin.Policy()
        s.order = list(range(21))
        s.low, s.high = np.zeros(21), np.full(21, 1.5)
        s.gravity = np.array([-1.0, 0.0, 0.0])
        s.hand = Mock()
        s.probe_links = list(range(1, 14))
        links = np.zeros((1, 14, 7))
        links[:, :, 6] = 1.0
        links[:, 1, 0] = 0.06
        s.hand.get_link_transforms.return_value = links
        s.hand.get_dof_positions.return_value = s.policy.nominal[None]
        s.view = Mock()
        self.position = np.array([0.0592, 0.0021, 0.1393])
        self.shaft = np.array([0.0, 0.0, 1.0])
        s.state = lambda: (self.position, self.shaft)
        s.resume()

    def test_guard_separates_approaching_thumb_without_actuating_pen(self):
        s = self.session
        links = s.hand.get_link_transforms.return_value
        links[0, 1, 0] = 0.020
        jac = np.zeros((1, 13, 6, 21))
        jac[0, 0, 0, 0] = 0.1
        s.hand.get_jacobians.return_value = jac
        q = np.full(21, 0.4)
        target = q.copy()
        target[0] = 0.2
        guarded = s._thumb_clearance(target, q)
        self.assertGreater(guarded[0], q[0])
        np.testing.assert_array_equal(guarded[1:], q[1:])
        s.hand.set_dof_positions.assert_not_called()

    def test_unload_pinch_without_masking_stall(self):
        s = self.session
        # Last significant motion in the stalled run. Small subsequent shaft
        # changes and swapping the two equivalent ends must not feed the timer.
        s.tick = 345
        self.shaft = np.array([-0.51008, -0.12772, 0.85059])
        s.step(0.95)
        self.shaft = -np.array([-0.49217, -0.27790, 0.82495])
        with patch.object(s.policy, "command", wraps=s.policy.command) as command:
            relief = []
            while s.tick < 496:
                self.assertTrue(s.step(0.95))
                relief.append(command.call_args.kwargs["relieve"])
        self.assertIn(True, relief)
        self.assertEqual(relief.index(True), spin.PINCH_TICKS - 1)
        start = relief.index(True)
        self.assertEqual(relief[start : start + spin.RELIEF_TICKS], [True] * spin.RELIEF_TICKS)
        self.assertFalse(relief[start + spin.RELIEF_TICKS])
        self.assertEqual(s.tick - s.last_motion_tick, 151)
        self.assertEqual(s.view.step.call_count, 151 * 8)
        s.view.step.assert_called_with(1 / 480)

    def test_tracking_is_bounded_and_relief_reduces_pressure(self):
        s = self.session
        q = s.policy.nominal.copy()
        q[10] -= 0.3
        q[14] += 0.3
        commands = []
        for relieve in (False, True):
            s.policy.reset()
            s.policy.target = s.policy.nominal.copy()
            command = s.policy.command(q, s.low, s.high, relieve=relieve)
            self.assertTrue(np.all((s.low <= command) & (command <= s.high)))
            self.assertLessEqual(command[2], s.policy.thumb_limit(command))
            self.assertLessEqual(np.max(abs(command - q)), 0.6 + 1e-9)
            commands.append(command)
        for j in (10, 14):
            delta = s.policy.nominal[j] - q[j]
            self.assertGreater((commands[0][j] - q[j]) / delta, 1)
            self.assertTrue(0 < (commands[1][j] - q[j]) / delta < 1)

    def test_brake_resume_and_drop(self):
        s = self.session
        s.tick = spin.PINCH_TICKS
        s.step(0.95)
        self.assertGreater(s.relief_until, s.tick)
        s.step(0.0)
        self.assertEqual(s.relief_until, 0)
        s.resume()
        self.assertEqual((s.tick, s.last_motion_tick, s.relief_until), (0, 0, 0))
        self.assertIsNone(s.policy.target)
        self.position[1] += 0.101
        self.assertFalse(s.step(-0.95))
        self.assertEqual(s.hand.set_dof_position_targets.call_count, 2)

    def test_moving_shaft_postpones_relief(self):
        s = self.session
        s.tick = spin.REVERSE_PINCH_TICKS
        self.shaft = np.array([0.0, 0.6, 0.8])
        s.step(-0.95)
        self.assertEqual(s.last_motion_tick, spin.REVERSE_PINCH_TICKS)
        for _ in range(spin.REVERSE_PINCH_TICKS - 1):
            s.step(-0.95)
            self.assertEqual(s.relief_until, 0)
        s.step(-0.95)
        self.assertGreater(s.relief_until, s.tick)

    def test_reverse_acquires_support_only_from_the_open_cradle(self):
        s = self.session
        s.acquiring = True
        with patch.object(s.policy, "observe", wraps=s.policy.observe) as observe:
            self.shaft = np.array([-0.28, 0.96, 0.0])
            for _ in range(6):
                s.step(-0.95)
            self.assertTrue(all(call.args[-1] > 0 for call in observe.call_args_list))
            self.position[1] = 0.035
            self.shaft *= -1
            for _ in range(36):
                s.step(-0.95)
                self.assertEqual(observe.call_args.args[-1], 0.0)
            s.step(-0.95)
            self.assertLess(observe.call_args.args[-1], 0)
            s.resume()
            s.step(-0.95)
            self.assertLess(observe.call_args.args[-1], 0)

    def test_stop_cancels_reverse_acquisition(self):
        s = self.session
        s.acquiring = True
        s.step(0.0)
        self.assertFalse(s.acquiring)
        self.assertEqual(s.reverse_at, 0)

    def test_policy_cadence_and_drive(self):
        s = self.session
        s.policy.net = Mock(wraps=s.policy.net)
        for drive in (0.95, -0.95, 0.0):
            for _ in range(6):
                self.assertTrue(s.step(drive))
        observations = [c.args[1]["obs"] for c in s.policy.net.run.call_args_list]
        self.assertEqual(np.vstack(observations).shape, (15, 729))
        np.testing.assert_allclose(
            np.vstack(observations)[:, 3], np.repeat([0.95, -s.policy.reverse_drive, 0], 5)
        )
        self.assertEqual(s.hand.set_dof_position_targets.call_count, 18)


if __name__ == "__main__":
    unittest.main()
