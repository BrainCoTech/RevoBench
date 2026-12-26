"""Unit tests for shared tabletop safety and ergonomic posture checks."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from revobench.tabletop.safety import verify_hand_posture


def _quat_from_basis(palm, web):
    palm = np.asarray(palm, dtype=float)
    palm /= np.linalg.norm(palm)
    web = np.asarray(web, dtype=float)
    web /= np.linalg.norm(web)
    z = np.cross(palm, web)
    z /= np.linalg.norm(z)
    mat = np.column_stack([palm, web, z])
    return Rotation.from_matrix(mat).as_quat()


class TestHandPosture(unittest.TestCase):
    def test_overhand_and_inward_postures_pass(self):
        # Right hand: palm down (-Z), thumb-web (+Y local) toward tool head (-X).
        q_right = _quat_from_basis([0, 0, -1], [-1, 0, 0])
        res = verify_hand_posture(
            np.tile(q_right, (4, 1)),
            "right",
            tool_axes=np.tile([-1.0, 0.0, 0.0], (4, 1)),
            max_pitch_deg=45.0,
        )
        self.assertAlmostEqual(res["max_palm_z"], -1.0, places=5)
        self.assertAlmostEqual(res["min_web_cos"], 1.0, places=5)
        self.assertAlmostEqual(res["max_pitch_deg"], 0.0, places=5)

        # Left hand: palm inward (+X world), thumb-web (-Y local) toward +X -> local +Y along -X.
        q_left = _quat_from_basis([1, 0, 0], [0, -1, 0])
        res_inward = verify_hand_posture(np.tile(q_left, (3, 1)), "left")
        self.assertGreaterEqual(res_inward["max_inward"], 0.99)

    def test_palm_up_rejected(self):
        q_supinated = _quat_from_basis([0, 0, 1], [-1, 0, 0])
        with self.assertRaisesRegex(RuntimeError, "Palm turned up"):
            verify_hand_posture(np.tile(q_supinated, (2, 1)), "right")

    def test_outward_wrist_roll_rejected(self):
        # Right hand palm facing outward (+X) instead of inward (-X) or downward (-Z).
        q_outward = _quat_from_basis([1, 0, 0], [0, 1, 0])
        with self.assertRaisesRegex(RuntimeError, "Unnatural wrist roll"):
            verify_hand_posture(np.tile(q_outward, (2, 1)), "right")

    def test_reversed_thumb_web_and_steep_pitch_rejected(self):
        q_right = _quat_from_basis([0, 0, -1], [1, 0, 0])
        with self.assertRaisesRegex(RuntimeError, "Thumb web points away"):
            verify_hand_posture(
                np.tile(q_right, (2, 1)),
                "right",
                tool_axes=np.tile([-1.0, 0.0, 0.0], (2, 1)),
            )

        q_ok = _quat_from_basis([0, 0, -1], [-1, 0, 0])
        steep = np.array([-np.cos(np.deg2rad(60)), 0.0, np.sin(np.deg2rad(60))])
        with self.assertRaisesRegex(RuntimeError, "Tool pitch exceeds"):
            verify_hand_posture(
                np.tile(q_ok, (2, 1)),
                "right",
                tool_axes=np.tile(steep, (2, 1)),
                max_pitch_deg=50.0,
            )


if __name__ == "__main__":
    unittest.main()
