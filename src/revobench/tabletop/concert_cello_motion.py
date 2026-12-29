"""Cello geometry in millimetres. X points out of the belly, Y towards C, Z to the nut."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


def rotation(axis, degrees):
    return Rotation.from_euler(axis, degrees, degrees=True).as_matrix()


BRIDGE = np.array([-135.0, 417.0, 840.0])
FRAME = rotation("y", -8) @ rotation("x", 16) @ rotation("z", 98)
PIN = np.array([-76, 0, (9 - BRIDGE[2] + 76 * FRAME[2, 0]) / FRAME[2, 2]])
ANCHOR = BRIDGE + FRAME @ PIN
SCALE = 690.0
RADII = np.array([1.45, 1.18, 0.95, 0.75])
STRINGS = "CGDA"
OPEN = np.array([36, 43, 50, 57])
HAIR = 24.5
START = 224.0


def string(i, s):
    u = s / SCALE
    v = 1 - i / 1.5
    nut = 60 + np.sqrt(72**2 - (11.5 * v) ** 2) - 72 + RADII[i] + 0.35
    bridge = 86 + np.sqrt(46**2 - (23.5 * v) ** 2) - 46
    return np.array([nut + (bridge - nut) * u, (11.5 + 12 * u) * v, SCALE - s])


def tangent(angle, travel, height=58, clearance=0):
    """Support plane of the four strings at the hair's upper edge."""
    r = rotation("z", angle)
    points = np.array([string(i, SCALE - height) for i in range(4)])
    reach = max(points @ r[:, 0] + RADII) + HAIR + clearance
    return BRIDGE + FRAME @ r @ [reach, -travel, height], FRAME @ r


def ready_bow():
    return tangent(9, START, clearance=0.25)


# Opening of the Prelude, Bach-Gesellschaft Ausgabe 27.1 (1879).
# The concluding G is sustained across a string change to the stopped C string.
NOTES = np.array(
    [43, 50, 59, 57, 59, 50, 59, 50] * 2
    + [43, 52, 60, 59, 60, 52, 60, 52] * 2
    + [43, 54, 60, 59, 60, 54, 60, 54]
    + [43, 43]
)
COURSES = np.searchsorted(OPEN, NOTES, side="right") - 1
COURSES[-1] = 0
LEAD = 25
SPAN = 23
TICKS = LEAD + SPAN * len(NOTES) + 33
STIFFNESS = np.array([600, 600, 600, 450, 450, 300, 300])
LAG = np.array([3, 3, 3, 4, 4, 6, 6])
RIGHT_SIGN = np.array([-1, 1, -1, 1, -1, 1, -1])

# Joint calibration in radians, ordered as in Manipulation. The small drive
# increments compress the compliant pads around the throat and the winding.
GRIP = np.array(
    [
        0.59198,
        0.60148,
        0.69605,
        1.51596,
        1.30731,
        -0.015085328,
        0.075741939,
        1.474173111,
        1.343681034,
        0.001151573,
        0.416548363,
        1.592099887,
        1.381454248,
        0.001042214,
        0.67346939,
        1.561871996,
        1.463863138,
        0.02,
        -0.06,
        1.48,
        1.39,
    ]
)
SQUEEZE = np.array(
    [
        0.003252588,
        0.016474918,
        0.004171696,
        -0.004416089,
        -0.004528979,
        0.005293089,
        0.007992925,
        0.016504825,
        0.008349492,
        0.000904654,
        0.002314136,
        0.005708737,
        0.002840527,
        0.000422226,
        0.002591092,
        0.004916037,
        0.002107709,
        -0.0,
        -0.0,
        -0.0,
        -0.0,
    ]
)
FIRST = np.array(
    [
        1.397155809,
        -1.015495033,
        -2.315236685,
        -2.384511339,
        -1.102351232,
        0.923534009,
        -0.517726736,
        1.601710833,
        1.356264993,
        0.491993306,
        0.328740985,
        0.100802942,
        0.061454181,
        0.771272324,
        0.110663724,
        0.641770521,
        -0.05019282,
        0.61814057,
        0.701790304,
        0.360632313,
        -0.217964637,
        0.180404293,
        1.423136441,
        0.708843076,
        -0.26798161,
        0.051951361,
        1.489549464,
        0.241690679,
    ]
)
INDEX_D = np.array([0.074193116, 0.453252572, 0.852426264, 0.383664259])
RING_D = np.array([-0.163315485, 0.407082917, 1.05575321, 0.238279787])


class Arm:
    """Local joint frames from the live articulation, converted to millimetres."""

    def __init__(self, robot, side):
        chain, self.axes, hand = robot.arms[side]
        self.links = chain.copy()
        self.links[:, :3, 3] *= 1000
        self.palm = hand.copy()
        self.palm[:3, 3] *= 1000
        self.home = robot.home[side, :7]

    def fk(self, q):
        from ..motion import forward

        return forward(self.links, self.axes, q - self.home)

    def solve(self, q, goal):
        for _ in range(10):
            links = self.fk(q)
            palm = links[-1] @ self.palm
            delta = np.r_[
                goal[:3, 3] - palm[:3, 3],
                Rotation.from_matrix(goal[:3, :3] @ palm[:3, :3].T).as_rotvec(),
            ]
            if np.linalg.norm(delta) < 1e-5:
                return q
            z = links[:, :3, 2] * self.axes[:, 2, None]
            jac = np.c_[np.cross(z, palm[:3, 3] - links[:, :3, 3]), z].T
            q = q + jac.T @ np.linalg.solve(jac @ jac.T, delta)
        raise RuntimeError("Unreachable cello pose")

    def compensation(self, arm):
        """Estimate the spring deflection under the bowing arm's inertia."""
        links = np.stack([self.fk(q) for q in arm])
        hand = links[:, 6] @ self.palm
        frames = np.concatenate([links, hand[:, None]], axis=1)
        # Approximate link centres of mass, with the grasped hand lumped at the wrist.
        offsets = np.array(
            [
                [0, 5.57, -30.76],
                [0.13, 61.70, 9.51],
                [9.69, 2.46, -46.27],
                [8.5, -47.18, 9.41],
                [-0.51, -1.01, -112.72],
                [0.33, -5.31, 0.30],
                [-0.09, -31.53, 8.9],
                [9.0, 0.0, 83.0],
            ]
        )
        mass = np.array([1.97, 2.244, 1.924, 1.609, 2.088, 0.725, 0.686, 1.04])
        p = (frames[:, :, :3, 3] + np.einsum("nkij,kj->nki", frames[:, :, :3, :3], offsets)) / 1000
        acc = np.diff(p, n=2, axis=0, prepend=p[:1], append=p[-1:]) * 60**2
        torque = np.cross(
            p[:, None] - links[:, :, None, :3, 3] / 1000, acc[:, None] * mass[None, :, None]
        )
        axes = links[:, :, :3, 2] * RIGHT_SIGN[None, :, None]
        return np.einsum("nijk,nik,ij->ni", torque, axes, np.triu(np.ones((7, 8)))) / STIFFNESS


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def bows(right, time, beats):
    angles = np.array([25, 11, -8, -26])[COURSES]
    roll = 9 + smooth(time / 15) * 2
    for j in range(1, len(angles)):
        roll += (angles[j] - float(angles[j - 1])) * smooth(0.5 + (beats - j) / 0.96)
    roll = gaussian_filter1d(roll, 1.5)
    # One slur in the first measure, then a longer final stroke.
    phase = np.clip(beats, 0, 41) + smooth((beats - 41) / 2.1) - smooth((beats - 10) / 2)
    travel = START + 21 * (1 - np.cos(phase * np.pi))
    # The frog sits in the arc of the MCP joints. Plan the palm only.
    grasp = rotation("y", 112.9) @ rotation("x", -11.75) @ rotation("z", 12.87)
    anchor = grasp @ [24.04, 2.72, 117.42]
    # Maintain normal load through the ascending G-D-A crossing.
    crossing = sum(np.exp(-(((beats - j - 0.68) / 0.25) ** 2)) for j in (17, 25, 33))
    arm = np.empty((len(time), 7))
    q = np.array([1.16188, -1.31383, -0.8671, -1.52481, 1.09828, 0.21665, -0.31469])
    for i in time:
        preload = (
            0.25
            - 2.25 * smooth(i / 18)
            - smooth(i / 16) * ((travel[i] - START) * 2 / START + 1.3 + 0.10 * (9 - roll[i]) / 3)
        )
        p, r = tangent(roll[i], travel[i], clearance=preload - 0.46 * crossing[i])
        target = np.eye(4)
        target[:3, :3] = r @ grasp
        target[:3, 3] = p - r @ anchor
        q = right.solve(q, target)
        arm[i] = q
    goals = np.empty((len(time), 28))
    goals[:, :7] = arm + np.gradient(arm, axis=0) * LAG + right.compensation(arm) * 1.04
    goals[0, :7] = arm[0]
    goals[:, 7:] = GRIP
    goals[1:, 7:] += SQUEEZE
    return goals


def fingering(left, beats):
    """Support the neck with the thumb and alternate A, D and bass stops."""
    q = np.tile(FIRST, (len(beats), 1))
    index = np.array([0.0027, -0.05015, 0.06293, 0.1041])
    little = np.array([0.0038, 0.0108, 0.0662, -0.20654])
    q[:, 12:16] += index
    q[:, 16:20] += [-0.00025, -0.016, 0.02421, 0.01914]
    q[:, 24:28] += little
    q[:, 17] -= 0.052
    q[:, 21] -= 0.042
    q[1:, 13] += 0.012
    q[1:, 25] += 0.009
    q[1:, 9] += 0.008

    def press(start, end):
        return smooth((beats - start + 0.22) / 0.32) - smooth((beats - end + 0.22) / 0.32)

    # Transfer support to the ring finger before releasing the open A.
    q[:, 21] += 0.063 * (press(2.3, 4.55) + press(10.3, 12.55) + press(15.5, 17.35))
    q[:, 13] -= 0.06 * (press(3, 4) + press(11, 12))
    second = smooth((beats - 15.65) / 0.95)
    q[:, 12:16] += second[:, None] * ((INDEX_D - FIRST[12:16]) * 0.61 - index)
    q[:, 13] += 0.007 * second
    on = (
        press(17.7, 19)
        + press(20, 23.45)
        + press(25.7, 27)
        + press(28, 31.45)
        + press(33.7, 35)
        + press(36, 39.4)
    )
    q[:, 17] += 0.069 * on
    # Clear the open G before landing the ring finger on D for F sharp.
    third = smooth((beats - 31.25) / 1.05)
    q[:, 20:24] += third[:, None] * (RING_D - FIRST[20:24])
    q[:, 21] += (
        0.051 * third
        - 0.106 * np.sin(np.pi * third)
        - 0.077 * (smooth((beats - 31.65) / 0.5) - smooth((beats - 32.44) / 0.56))
    )
    q[:, 13] += 0.004 * third
    q[:, 12:16] += press(34.30, 36.75)[:, None] * [0, 0.038, -0.088, 0.032]

    # Move the entire hand down the neck while playing the open G.
    shift = smooth((beats - 39.9) / 1.25)
    q[:, 21] -= 0.07 * smooth((beats - 39.99) / 0.33)
    # Keep contact across the hand shift by rolling the index towards D
    # and placing the middle pad on A once the F sharp has sounded.
    q[:, 12:16] += smooth((beats - 39.45) / 0.65)[:, None] * [0, -0.021, 0.052, -0.012]
    q[:, 13] -= 0.024 * shift
    q[:, 17] += 0.066 * smooth((beats - 39.12) / 0.5) - 0.024 * shift
    q[:, 25] -= 0.032 * shift + 0.011 * np.sin(np.pi * shift)
    q[:, 24:28] -= shift[:, None] * little
    q[:, 9] -= 0.027 * shift
    a = FIRST[:7]
    palm = left.fk(a)[-1] @ left.palm
    for i in np.flatnonzero(shift):
        goal = palm.copy()
        goal[:3, 3] -= FRAME[:, 2] * 54 * shift[i]
        a = left.solve(a, goal)
        q[i, :7] = a
    q[:, :7] += np.gradient(q[:, :7], axis=0) * LAG
    for j in [9, 13, 17, 21, 25]:
        q[1:, j] += np.gradient(q[1:, j]) * 4.3
    return q


def plan(robot):
    time = np.arange(TICKS + 1)
    beats = (time - LEAD) / SPAN
    left = fingering(Arm(robot, 0), beats)
    right = bows(Arm(robot, 1), time, beats)
    q = np.stack([left, right], axis=1)
    labels = [
        "Ready" if b < 0 else f"BWV 1007 · {STRINGS[COURSES[min(int(b), len(NOTES) - 1)]]}"
        for b in beats[1:]
    ]
    return q[0], list(zip(labels, q[1:], strict=True))


class BowPressure:
    """Once per control tick, trim the arm along the measured hair normal.

    Use the previous eight impulses, not the planned string, and use the
    observed air gap to recover from transient loss of contact at crossings.
    """

    def __init__(self, sim):
        self.axes = [sim.meta.link_names.index(f"Link{k}_R") for k in range(1, 8)]
        self.integral = 0.0
        self.filtered = 0.0
        self.count = 0

    def update(self, task, q):
        u = task.poses
        cello, bow = Rotation.from_quat(u[:, 3:]).as_matrix()
        n = bow[:, 0]
        local = cello.T @ n
        p = cello.T @ (u[1, :3] - u[0, :3]) * 1000
        along = cello.T @ bow[:, 1]
        height = (p - along * (p @ along))[2]
        points = np.array([string(j, SCALE - height) for j in range(4)])
        gaps = (p - points) @ local - RADII - HAIR - 7 * abs(local[2] + 0.033 * local[0])
        j = gaps.argmin()
        force = (
            sum(x[6] for x in task.contacts[self.count :] if "hair" in x[3:5] and "cello" in x[1:3])
            / 8
        )
        self.count = len(task.contacts)
        arm = task.links[-1][self.axes]
        axes = Rotation.from_quat(arm[:, 3:]).as_matrix()[:, :, 2] * RIGHT_SIGN[:, None]
        jac = np.cross(axes, cello @ points[j] + (u[0, :3] - arm[:, :3]) * 1000) @ n
        weight = jac / STIFFNESS
        raw = np.clip(gaps[j], 0, 4) + np.clip(0.47 - force, -0.85, 0.47) * 0.93
        self.integral = np.clip(self.integral + 0.24 * raw, -7, 20)
        self.filtered = 0.4 * self.filtered + 0.6 * raw
        out = q.copy()
        shift = self.integral + 0.96 * self.filtered
        out[1, :7] -= shift * weight / (weight @ jac)
        return out
