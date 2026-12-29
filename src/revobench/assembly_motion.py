"""Assembly motion in the viewer's (left, right) x 28 named joint order.

The grasp and stroke knots were refit to the public MT thumb travel. No
workpiece trajectory or simulated world state is stored in the parameters.
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

# x, reference grasp height, seated height, and three pad increments in mm.
STATIONS = (
    (-0.213, 0.879, 0.8835, (4.5, 2.1, 2.8)),
    (0.024, 0.8717, 0.845, (10.0, 9.0, 10.0)),
    (0.205, 0.869, 0.835, (5.0, 3.5, 3.5)),
)
# Damping/stiffness in control ticks, shared RevoTron absolute-position servos.
LAG = 60 * np.r_[30 / np.array([600, 600, 600, 450, 450, 300, 300]), np.full(21, 8 / 80)]
MAX_CHANGE = 0.98 * np.r_[np.full(7, 6.2832), np.full(21, 10.0)] / 60
FOLLOWERS = ("middle", "ring", "little")


def smooth(t):
    u = np.clip(t, 0.0, 1.0)
    return u**3 * (10 + u * (6 * u - 15))


def ramp(n):
    return smooth(np.arange(1, n + 1) / n)


def segment(path):
    q = np.asarray(path)
    t = np.arange(len(q))
    return q + LAG * CubicSpline(t, q, bc_type="clamped")(t, 1)


def join(a, b, n, open_thumb=False):
    f = ramp(n)
    q = a + f[:, None] * (b - a)
    if open_thumb:
        q[:, 9] -= 0.64 * f * (1 - f)
    return segment(np.vstack((a, q)))[1:]


def offset(sim, side, q, delta, angle=0.0):
    full = sim.home.copy()
    full[side] = q
    translation = np.zeros((2, 3))
    translation[side] = delta
    rotation = np.zeros((2, 3))
    rotation[side, 2] = angle
    return sim.shift(full, translation, rotation)[side]


class Grasp:
    """Retarget the tripod grasp about the workpiece centre, preserving fingertip clearance."""

    def __init__(self, sim, index, seed):
        self.sim = sim
        self.index = index
        self.side = int(index != 0)
        self.seed = np.array(seed)
        x, z, self.goal, grip = STATIONS[index]
        self.origin = np.array([x, 0.547, z])
        full = sim.home.copy()
        full[self.side] = self.seed
        self.radius = sim.palms(full)[self.side, :3, 3] - self.origin
        self.grip = np.array(grip) * 0.001
        self.angle = np.pi / 6 if index == 0 else 0.0

    def pose(self, y, z, angle=0.0, grip=None):
        delta = np.array([0.0, y - self.origin[1], z - self.origin[2]])
        if angle:
            delta += Rotation.from_rotvec([0, 0, angle]).apply(self.radius) - self.radius
        q = offset(self.sim, self.side, self.seed, delta, angle)
        # Thumb, index and middle MCP. The rest of the hand stays free.
        q[[9, 13, 17]] += (self.grip if grip is None else grip) / 0.092
        return q

    def pick(self, home):
        approach, down, close, lift = (70, 36, 32, 40) if self.index == 0 else (50, 28, 30, 34)
        bottom = (0.83525, 0.8351, 0.8345)[self.index]
        # Descend with the open fingers above the fixture. Ease the pads
        # down to grasp height as they close around the workpiece.
        hover = bottom + (0.0 if self.index == 2 else 0.003)
        above = self.pose(0.472, 0.9065, grip=-0.009)
        path = list(home + ramp(approach)[:, None] * (above - home))
        path.extend(
            self.pose(0.472, 0.9065 + (hover - 0.9065) * f, grip=-0.009) for f in ramp(down)
        )
        for i in range(1, close + 1):
            z = hover + (bottom - hover) * smooth(i / 16)
            grip = -0.009 + (0.009 + self.grip) * smooth(i / 24)
            path.append(self.pose(0.472, z, grip=grip))
        path.extend(self.pose(0.472, bottom + (0.9125 - bottom) * f) for f in ramp(lift))
        return segment(path)

    def carry(self):
        path = [
            self.pose(0.472 + 0.15 * f, 0.9125 + 0.006 * np.sin(f * np.pi), self.angle * f)
            for f in ramp(72)
        ]
        return segment(path + [path[-1]] * 10)

    def lower(self):
        n, hold = (80, 24) if self.index == 0 else (64, 11)
        path = [self.pose(0.622, 0.9125 + (self.goal - 0.9125) * f, self.angle) for f in ramp(n)]
        return segment(path + [path[-1]] * hold)

    def release(self, y):
        n, hold = (22, 18) if self.index == 0 else (20, 9)
        if self.index == 1 and y < 0.622 - 0.00025:
            n, hold = 24, 5
        path = [
            self.pose(0.622, self.goal, self.angle, self.grip - (self.grip + 0.010) * f)
            for f in ramp(n)
        ]
        return segment(path + [path[-1]] * hold)

    def withdraw(self, home):
        path = [self.pose(0.622, self.goal + 0.058 * f, grip=-0.010) for f in ramp(28)]
        last = path[-1]
        path.extend(last + (home - last) * f for f in ramp(54))
        return segment(path + [home] * 11)


def carry_residual(q, weights, t, thumb):
    """Apply the learned correction in the reference motion's time coordinates."""
    bias, balance, relief, curl = weights
    gate = smooth((t - 110) / 26) - smooth((t - 355) / 22)
    grip = gate * (bias - relief * np.clip(thumb - 0.3, 0, 0.7))
    q[[9, 13, 17]] += grip + gate * balance * np.array([0, 1, -1])
    for i, lag in ((21, 0), (25, 5)):
        bend = smooth((t - 87 - lag) / 56) - smooth((t - 345 - lag) / 54)
        q[i : i + 3] += bend * curl * np.array([0.56, 1.0, 0.48])


class FingerRoll:
    """Regulate pad preload with MT and use nut yaw to scale the other three fingers."""

    def __init__(self, cfg, weights):
        self.cfg = cfg
        self.weights = weights
        self.grid = CubicSpline(np.linspace(0, 1, 5), cfg["basis"], bc_type="natural")
        self.rest = np.array(cfg["seed"])
        for i, finger in enumerate(FOLLOWERS):
            self.rest[16 + 4 * i : 20 + 4 * i] = cfg["follow"][finger]["rest_rad"]
        self.rest[7:16] = self.grid(0)[0] - 0.001 * cfg["clearance_mm"] * self.grid(0)[1]

    def plan(self, rest, stroke, yaw):
        # Follow the moving sides of a hexagon. Each stroke starts open,
        # closes, drives, then clears the corners before returning.
        amp = self.cfg["arc"]
        correction = self.cfg["yaw_follow_gain"]
        if stroke >= 15:
            amp += 0.004
        error = np.rad2deg(yaw % (np.pi / 3) - np.pi / 6)
        sweep = amp + np.clip(correction * error / 60, -0.045, 0.045)
        t = np.arange(46)
        f = smooth((t - 8) / 17)
        u = self.cfg["arc"] * (f - smooth((t - 31) / 14))
        close = smooth(t / 8) - smooth((t - 25) / 6)
        points, self.grad = np.moveaxis(self.grid(u), 1, 0)
        preload = self.cfg["preload_mm"]
        gap = self.cfg["clearance_mm"]
        fingers = points + self.grad * 0.001 * ((preload + gap) * close - gap)[:, None]
        self.path = np.tile(rest, (46, 1))
        self.path[:, 7:16] = fingers + 6 * CubicSpline(t, fingers, bc_type="clamped")(t, 1)
        for i, finger in enumerate(FOLLOWERS):
            motion = self.cfg["follow"][finger]
            phase = t[:, None] - motion["lag_frames"]
            start = np.array([7, 2, 4, 6])
            peak = np.array([24, 19, 21, 23])
            stop = np.array([40, 36, 38, 40])
            bend = smooth((phase - start) / (peak - start)) - smooth((phase - peak) / (stop - peak))
            self.path[:, 16 + 4 * i : 20 + 4 * i] += bend * motion["sweep_rad"] * (sweep / amp)
        self.stroke = stroke

    def command(self, t, pressure):
        q = self.path[t].copy()
        thumb, index = pressure[73:104].max(), pressure[161:182].max()
        params = self.weights["62"] if self.stroke < 30 else self.weights["finish"]["params"]
        shear, load, relief, follow = params[:4]
        # MT is the calibrated, diffused signal. Regulate each pad separately.
        gate = smooth((t - 6) / 6) - smooth((t - 23) / 5)
        bias = load - np.clip(np.array([thumb, index]) * relief, 0.0, 0.75)
        if len(params) == 6:
            bias += params[4:]
        q[7:16] += self.grad[t] * 0.001 * gate * np.repeat(bias, [5, 4])
        q[[7, 12]] += gate * shear * np.array([0.6, 1.0])
        q[16:] += follow * (q[16:] - self.rest[16:])
        return q
