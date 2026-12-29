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
# About 0.7 s without a handover. Allow the slower reverse drive a little longer.
PINCH_TICKS = 41
REVERSE_PINCH_TICKS = 44
RELIEF_TICKS = 12
# The thumb's distal link runs along Y. The other phalanges run along Z.
# Sample the length of each link, including the ends of the silicone pads.
PROBES = np.array(
    [[[0, 0.003, 0], [0, 0.014, 0], [0, 0.024, 0]]]
    + [[[0, 0, 0.002], [0, 0, 0.012], [0, 0, 0.022]]] * 12
)


class Policy:
    """Ten measured frames, in the checkpoint's named joint order."""

    def __init__(self):
        cfg = json.loads((POLICY / "config_v40.json").read_text())
        self.names = cfg["joint_names_clip"]
        self.nominal = np.array(cfg["nominal_qpos_clip"])
        self.reverse_drive = cfg["nominal_mode_drive"]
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
        # The reverse branch closes the index finger too early at full drive.
        drive = max(drive, -self.reverse_drive)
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

    def command(self, q, low, high, *, relieve=False):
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
        # The 80/8 position drives lag the reference by about 100 ms. Close
        # the tracking error before the next finger arrives. Bound the offset
        # from the measured pose to roughly one drive time constant of slew.
        gain = 0.25 if relieve else 4.0
        offset = np.clip(gain * (target - q) + lead, -0.6, 0.6)
        command = np.clip(q + offset, low, high)
        command[2] = min(command[2], self.thumb_limit(command))
        return command


class PenSpin(Physics):
    def __init__(self, stage, edits):
        self.policy = Policy()
        super().__init__(stage, edits, "pen_spin")

    def bind(self):
        self.pen = self.view.create_rigid_body_view("/Object")
        self.order = [self.meta.dof_names.index(n) for n in self.policy.names]
        links = ["right_thumb_DIP_Link"] + [
            f"right_{digit}_{joint}_Link"
            for digit in ("index", "middle", "ring", "little")
            for joint in ("DIP", "PIP", "MCP")
        ]
        self.probe_links = [self.meta.link_names.index(n) for n in links]
        limits = self.hand.get_dof_limits()[0, self.order]
        self.low, self.high = limits[:, 0] + 1e-4, limits[:, 1] - 1e-4
        self.obj = self.stage.GetPrimAtPath("/World/Objects/pen")
        base = self.hand.get_link_transforms()[0, self.meta.link_names.index("right_hand_base_link")]
        self.origin = base[:3].copy()
        self.palm = Rotation.from_quat(base[3:]).inv()
        self.gravity = self.palm.apply([0, 0, -1])
        self.resume()
        self.acquiring = True

    def resume(self):
        # A new command after a pause starts from the measured grip, without moving the pen.
        self.policy.reset()
        self.tick = self.last_motion_tick = 0
        self.relief_until = 0
        self.acquiring = False
        self.reverse_at = 0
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

    def _thumb_clearance(self, target, q):
        """Project approaching thumb/finger pairs onto separating drive directions."""
        poses = self.hand.get_link_transforms()[0, self.probe_links]
        rotations = Rotation.from_quat(poses[:, 3:]).as_matrix()
        lever = PROBES @ rotations.transpose(0, 2, 1)
        centers = poses[:, None, :3] + lever
        delta = centers[0, :, None] - centers[1:].reshape(-1, 3)
        distance = np.linalg.norm(delta, axis=-1)
        if distance.min() > 0.044:
            return target

        # A fixed-base articulation omits the base row in its spatial Jacobian.
        rows = np.array(self.probe_links) - 1
        jac = self.hand.get_jacobians()[0, rows][:, :, self.order].astype(float)

        def gradient(link, point, normal):
            return normal @ jac[link, :3] + np.cross(lever[link, point], normal) @ jac[link, 3:]

        for _ in range(4):
            i, j = np.unravel_index(distance.argmin(), distance.shape)
            if distance[i, j] > 0.044:
                break
            normal = delta[i, j] / max(distance[i, j], 1e-9)
            g = gradient(0, i, normal) - gradient(1 + j // 3, j % 3, normal)
            travel = g @ (target - q)
            # The position servo closes about a sixth of its error per tick.
            minimum = (0.024 - distance[i, j]) * 6
            if travel < minimum:
                target = target + g * ((minimum - travel) / (g @ g + 1e-8))
            distance[i, j] = np.inf
        return np.clip(target, self.low, self.high)

    def _safe_drive(self, target, q, braking):
        # Keep the four abduction angles ordered at the next drive update.
        spread = q[5::4] + 0.14 * (target[5::4] - q[5::4])
        for _ in range(4):
            overlap = np.maximum(np.diff(spread) + 0.031, 0.0) * 0.5
            spread[:-1] += overlap
            spread[1:] -= overlap
        target[5::4] = np.clip(
            q[5::4] + (spread - q[5::4]) / 0.14, self.low[5::4], self.high[5::4]
        )
        target[2:5] = np.minimum(target[2:5], [1.114, 0.647, 0.18])
        # Reduce drive authority after the initial handovers. During braking
        # keep damping from the position servos, with much less displacement.
        gain = 0.933 if self.tick < 157 else 0.8158
        target = self._thumb_clearance(q + gain * (target - q), q)
        return q + 0.10 * (target - q) if braking else target

    def _grip_drive(self, drive, pos, shaft):
        # From the open cradle the reverse policy wedges the pen between
        # index and middle. Use the normal grasp roll until the transverse
        # shaft leans into the thumb side, then brake as for a live reversal.
        if drive >= 0:
            self.acquiring = False
            self.reverse_at = 0
            return drive
        if self.acquiring:
            supported = pos[1] > 0.02 and shaft[0] * shaft[1] < 0
            if self.tick < 240 and not (supported and self.can_reverse()):
                return -drive
            self.acquiring = False
            self.reverse_at = self.tick + 36
        return 0.0 if self.tick < self.reverse_at else drive

    def step(self, drive):
        # 50 Hz policy, 60 Hz position commands, eight 480 Hz PhysX substeps.
        pos, shaft = self.state()
        if np.linalg.norm(pos - [0.0592, 0.0021, 0.1393]) > 0.10:
            return False
        if abs(self.last_shaft @ shaft) < 0.98:
            self.last_shaft, self.last_motion_tick = shaft, self.tick
        drive = self._grip_drive(drive, pos, shaft)
        # Unload a sustained pinch for a short interval, then allow a full
        # handover before trying again. Only measured motion resets the watchdog.
        wait = REVERSE_PINCH_TICKS if drive < 0 else PINCH_TICKS
        if not drive:
            self.relief_until = 0
        elif self.tick - max(self.last_motion_tick, self.relief_until) >= wait:
            self.relief_until = self.tick + RELIEF_TICKS
        q = self.hand.get_dof_positions()[0, self.order].astype(float)
        if self.tick % 6 != 1:
            self.policy.observe(q, pos, shaft, self.gravity, drive)
        command = np.empty((1, 21), np.float32)
        target = self.policy.command(
            q, self.low, self.high, relieve=self.tick < self.relief_until
        )
        command[0, self.order] = self._safe_drive(target, q, not drive)
        self.hand.set_dof_position_targets(command, np.array([0], np.int32))
        for _ in range(8):
            self.view.step(1 / 480)
        self.tick += 1
        return True

    def show_objects(self):
        show_pose(self.obj, self.pen.get_transforms()[0])
