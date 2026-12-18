"""PenSpin v4.0 in a private PhysX scene. Only the right hand drives the free pen."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation

from .physics import Physics, show_pose

AXIS = np.array([0.931315, -0.115210, 0.345512])
AXIS /= np.linalg.norm(AXIS)
POLICY = Path(__file__).with_name("policies") / "pen_spin"


class Policy:
    """Ten measured frames, in the checkpoint's named joint order."""

    def __init__(self):
        cfg = json.loads((POLICY / "config_v40.json").read_text())
        self.names = cfg["joint_names_clip"]
        self.nominal = np.array(cfg["nominal_qpos_clip"])
        self.thumb = np.radians(cfg["thumb_mcp_max_table_deg"])
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.net = ort.InferenceSession(
            str(POLICY / "policy_v40.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def reset(self):
        self.target = None
        self.action = np.zeros(21)
        self.velocity = np.zeros(21)

    def thumb_limit(self, q):
        # The 5 degree grid gives the thumb MCP limit for each opposition pose.
        xy = np.degrees(q[:2, None]) / 5
        return map_coordinates(self.thumb, xy, order=1, mode="nearest")[0] - np.radians(1)

    def observe(self, q, position, shaft, gravity, drive):
        previous = q if self.target is None else self.target
        # Symmetric pen representation, invariant to exchanging the two ends.
        x, y, z = shaft
        pen = np.r_[
            0.15 * np.tanh(position / 0.15), shaft**2, np.sqrt(2) * np.array([x * y, x * z, y * z])
        ]
        frame = (q, np.clip(q - previous, -1.5, 1.5), pen, self.action)
        if self.target is None:
            self.history = [np.tile(value, (10, 1)) for value in frame]
        else:
            for block, value in zip(self.history, frame):
                block[:-1] = block[1:]
                block[-1] = value
        obs = np.concatenate([AXIS, [drive], *(b.ravel() for b in self.history), gravity, [0, 0]])
        self.action = self.net.run(["actions"], {"obs": obs[None].astype(np.float32)})[0][0]
        if self.action.shape != (21,) or not np.isfinite(self.action).all():
            raise ValueError("Invalid PenSpin joint command")

    def command(self, q, low, high):
        # Rescale the checkpoint's 50 Hz smoothing and slew to the 60 Hz position drive.
        previous = q if self.target is None else self.target
        goal = self.nominal + np.clip(0.85 * self.action, -1.15, 1.15)
        smooth = previous + (1 - 0.58 ** (50 / 60)) * (goal - previous)
        target = np.clip(smooth, low, high)
        target[2] = min(target[2], self.thumb_limit(target))
        slew = np.radians(340) / 60
        target = previous + np.clip(target - previous, -slew, slew)
        if target[2] > self.thumb_limit(target):
            # Stay on the same safe side of the thumb/palm boundary during the slew.
            a, b = previous.copy(), target.copy()
            for _ in range(10):
                mid = (a + b) / 2
                if mid[2] <= self.thumb_limit(mid):
                    a = mid
                else:
                    b = mid
            target[:3] = a[:3]
        if self.target is not None:
            self.velocity = 0.65 * self.velocity + 0.35 * 60 * (target - previous)
        self.target = target
        lead = 0.1 * np.clip(0.3 * self.velocity, -np.radians(320), np.radians(320))
        lead[(smooth - target) * np.sign(lead) > 1e-5] = 0
        return np.clip(target + lead, low, high)


class PenSpin(Physics):
    def __init__(self, stage, edits):
        self.policy = Policy()
        super().__init__(stage, edits, "pen_spin")

    def bind(self):
        self.pen = self.view.create_rigid_body_view("/Object")
        self.order = [self.meta.dof_names.index(n) for n in self.policy.names]
        limits = self.hand.get_dof_limits()[0, self.order]
        self.low, self.high = limits[:, 0] + 1e-4, limits[:, 1] - 1e-4
        self.obj = self.stage.GetPrimAtPath("/World/Objects/pen")
        base = self.hand.get_link_transforms()[0, self.meta.link_names.index("right_hand_base_link")]
        self.origin = base[:3].copy()
        self.palm = Rotation.from_quat(base[3:]).inv()
        self.gravity = self.palm.apply([0, 0, -1])
        self.resume()

    def resume(self):
        # A new command after a pause starts from the measured grip, without moving the pen.
        self.policy.reset()
        self.tick = self.last_motion_tick = 0
        self.last_shaft = self.state()[1]

    def state(self):
        pose = self.pen.get_transforms()[0]
        pos = self.palm.apply(pose[:3] - self.origin)
        shaft = self.palm.apply(Rotation.from_quat(pose[3:]).apply([1, 0, 0]))
        return pos, shaft

    def can_reverse(self):
        # At a shared 50/60 Hz cycle boundary, prefer a shaft at least 60° from finger Z.
        if self.tick % 6:
            return False
        _, shaft = self.state()
        return abs(shaft[2]) <= 0.5

    def step(self, drive):
        # 50 Hz policy, 60 Hz position commands, eight 480 Hz PhysX substeps.
        pos, shaft = self.state()
        if np.linalg.norm(pos - [0.0592, 0.0021, 0.1393]) > 0.10:
            return False
        if abs(self.last_shaft @ shaft) < 0.98:
            self.last_shaft, self.last_motion_tick = shaft, self.tick
        q = self.hand.get_dof_positions()[0, self.order].astype(float)
        if self.tick % 6 != 1:
            self.policy.observe(q, pos, shaft, self.gravity, drive)
        command = np.empty((1, 21), np.float32)
        command[0, self.order] = self.policy.command(q, self.low, self.high)
        self.hand.set_dof_position_targets(command, np.array([0], np.int32))
        for _ in range(8):
            self.view.step(1 / 480)
        self.tick += 1
        return True

    def show_objects(self):
        show_pose(self.obj, self.pen.get_transforms()[0])
