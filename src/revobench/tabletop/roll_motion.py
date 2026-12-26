"""Bimanual pass from home. All translations below are palm displacements in mm."""

import numpy as np
from scipy.interpolate import CubicSpline

from ..motion import joint_spline
from .safety import require

# The receiving middle pad faces the incoming ball. The right middle and
# ring pads brush up the trailing side as the ball leaves the hand.
WAIT = np.array(
    [
        1.6452067931501784,
        -1.2735306913867857,
        -0.7097069332163023,
        -1.9030605733207668,
        -0.28500801506818013,
        0.7596479014724352,
        1.2933237132662019,
        0.68,
        0.47,
        0.23,
        0.29,
        0.19,
        0.03,
        0.28,
        0.39,
        0.22,
        0.0,
        0.32,
        0.25,
        0.22,
        -0.01,
        0.26,
        0.33,
        0.22,
        -0.03,
        0.26,
        0.44,
        0.22,
    ]
)
SERVE = np.array(
    [
        1.6758853602266963,
        -1.0222827665395295,
        -0.7182059118577593,
        -2.0032406379700025,
        -0.2850718679734698,
        0.6829625434798381,
        1.1698866406378745,
        0.68,
        0.47,
        0.23,
        0.29,
        0.19,
        0.03,
        0.22,
        0.36,
        0.215,
        0.0,
        0.26,
        0.22,
        0.215,
        -0.01,
        0.2,
        0.3,
        0.215,
        -0.03,
        0.2,
        0.41,
        0.215,
    ]
)
# An overhand grasp about the resting centre. The thumb opposes the arc
# of the four fingers just below the equator. Only MCP flexion closes it.
GRIP = np.array(
    [
        1.443244181866829,
        -1.1776929856605494,
        -0.8636801299237556,
        -1.8402457650947426,
        1.2396667438947255,
        0.7656403895636679,
        -0.5065218944479625,
        1.699253013970167,
        1.2406059089279806,
        0.28958747029558723,
        0.1206570502673358,
        0.8440711151375687,
        -0.04,
        0.8514193099547148,
        0.70193168570971,
        0.5382257441579917,
        -0.047,
        0.7274255110795511,
        0.7014325581134003,
        0.5026058592062104,
        -0.05,
        0.7490820887713097,
        0.5119963153365691,
        0.6511068989236424,
        -0.06,
        0.7176185086629843,
        0.6508367724447873,
        0.6088702872434245,
    ]
)
MCP = [9, 13, 17, 21, 25]
OPEN = GRIP.copy()
OPEN[MCP] -= [0.220, 0.319, 0.207, 0.202, 0.240]


def plan(robot):
    home = robot.home
    ready = np.stack([WAIT, SERVE])
    above = robot.shift(ready, np.array([[-15, 0, 55], [15, 0, 55]]) / 1000)
    poses = [home] * 12 + list(joint_spline(home, (73, above), (25, ready))) + [ready] * 10

    def follow(side, *knots):
        track = np.array([(0, 0, 0, 0), *knots])
        curve = CubicSpline(track[:, 0], track[:, 1:], bc_type="clamped")
        for offset in np.diff(curve(np.arange(track[-1, 0] + 1)), axis=0):
            delta = np.zeros((2, 3))
            delta[side] = offset / 1000
            poses.append(robot.shift(poses[-1], delta))

    def move(side, ticks, goal):
        for row in joint_spline(poses[-1][side], (ticks, goal)):
            pose = poses[-1].copy()
            pose[side] = row
            poses.append(pose)

    def hold(ticks):
        poses.extend([poses[-1]] * ticks)

    follow(
        1, (10, -11, 0, 0), (17, -36, 0, 5), (23, -70, 0, 18), (30, -93, 0, 52), (46, -48, 0, 70)
    )
    move(1, 100, home[1])
    hold(19)
    # Let the pad unload along its normal before turning palm down.
    follow(0, (14, -5, 0, 3), (32, -36, 0, 28), (48, -57, 0, 65))
    opened = np.stack([OPEN, home[1]])
    move(0, 132, robot.shift(opened, [[0, 0, 0.075], [0, 0, 0]])[0])
    follow(0, (42, 0, 0, -75))
    move(0, 41, GRIP)
    hold(12)
    follow(0, (47, 0, 0, 75))
    hold(35)
    follow(0, (52, 0, 0, -76.3))
    hold(22)
    rest = poses[-1][0].copy()
    rest[MCP] -= [0.0995, 0.107, 0.063, 0.059, 0.072]
    move(0, 50, rest)
    hold(20)
    move(0, 49, robot.shift(opened, [[0, 0, -0.0013], [0, 0, 0]])[0])
    follow(0, (45, 0, 0, 70))
    move(0, 129, home[0])
    hold(38)
    phases = [
        (110, "Reach"),
        (130, "Ready"),
        (149, "Push"),
        (210, "Free roll"),
        (285, "Catch and brake"),
        (333, "Clear"),
        (465, "Turn palm down"),
        (507, "Surround"),
        (560, "Grasp"),
        (607, "Lift"),
        (642, "Hold"),
        (694, "Set down"),
        (835, "Release"),
        (1009, "Withdraw"),
        (1047, "Settle"),
    ]
    q = np.stack(poses)
    low, high = robot.bounds.transpose(2, 0, 1)
    require(len(q) == phases[-1][0], "Incomplete pass")
    require(np.all((low <= q) & (q <= high)), "Joint limit")
    require(np.max(np.abs(np.diff(q, axis=0))) * 60 <= 2, "Joint speed")
    return [
        (next(label for stop, label in phases if i < stop), pose.ravel())
        for i, pose in enumerate(poses)
    ]
