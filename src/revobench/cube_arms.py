"""Slow independent wrist and elbow motion for the two RevoTron arms."""

import numpy as np
from scipy.spatial.transform import Rotation

from .motion import forward


class ArmSway:
    """Track wrist pose and elbow position at 20 Hz, interpolating at 60 Hz."""

    def __init__(self, sim, side, arm, seed):
        self.links, self.axes, self.mount = sim.arms[side]
        self.zero = sim.home[side, :7]
        self.low, self.high = sim.bounds[side, :7].T
        self.q = arm.copy()
        self.palm, self.elbow = self.pose(arm)
        rng = np.random.default_rng(seed * 997 + (224737, 104729)[side])
        # Independent phases for xyz, roll/pitch/yaw and elbow x/z.
        rates = np.array([[21, 18, 25, 27, 19, 23, 20, 24], [37, 33, 43, 46, 35, 41, 36, 40]])
        self.rates = rates * (2 * np.pi / 100) * rng.uniform(0.92, 1.08, rates.shape)
        self.phase = rng.uniform(0, 2 * np.pi, rates.shape)
        self.amp = np.r_[0.020, 0.016, 0.018, np.radians([3.8, 3.2, 6]), 0.014, 0.014]
        if not side:
            self.amp[6] *= -1

    def pose(self, q):
        self.chain = forward(self.links, self.axes, q - self.zero)
        return self.chain[-1] @ self.mount, self.chain[3, :3, 3]

    def next_pose(self, t):
        ramp = 0.5 - 0.5 * np.cos(np.pi * min(t, 1.0))
        waves = np.sin(self.rates * t + self.phase) - np.sin(self.phase)
        motion = ramp * self.amp * (np.array([0.62, 0.38]) @ waves)
        target = Rotation.from_euler("xyz", motion[3:6]).as_matrix() @ self.palm[:3, :3]
        palm, elbow = self.pose(self.q)
        delta = self.palm[:3, 3] + motion[:3] - palm[:3, 3]
        angle = Rotation.from_matrix(target @ palm[:3, :3].T).as_rotvec()
        bend = (self.elbow - elbow)[[0, 2]] + motion[6:]

        # Damped differential IK. The redundant joint keeps the elbow outboard.
        axes = self.chain[:, :3, 2] * self.axes[:, 2:3]
        origins = self.chain[:, :3, 3]
        wrist = np.cross(axes, palm[:3, 3] - origins)
        arm = np.cross(axes, elbow - origins)
        arm[3:] = 0
        jac = np.c_[50 * wrist, 16 * axes, 8 * arm[:, [0, 2]]]
        change = np.linalg.solve(
            jac @ jac.T + 1.5**2 * np.eye(7), jac @ np.r_[50 * delta, 16 * angle, 8 * bend]
        )
        self.q = np.clip(self.q + np.clip(change, -0.020, 0.020), self.low + 0.04, self.high - 0.04)
        return self.q
