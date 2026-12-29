"""60 Hz joint drives for passing the baseball cap between the two hands."""

import numpy as np
from scipy.spatial.transform import Rotation

from ..motion import forward, joint_spline, reach
from .safety import require
from .verify_hat import DESK, HZ, SUBSTEPS

# Offline IK, in Manipulation.joint_names order. Approach over the upper
# edge of the side-lying bill with the thumb web up and in. Keep ring and
# little fingers curled clear of the crown while index and middle oppose
# the thumb. The right thumb meets the front panel from outside.
# The 3x4 frames use mm above the desk, except CROWN (right wrist in cap space).
# fmt: off
LEFT_ARM = np.array([
    1.1661965950, -1.0049430226, -1.0713032332, -1.6032126529, 0.3948599092, -0.6594714871, -0.6221446345,
])
PINCH_OPEN = np.array([
    1.4431414051, 1.4256999849, 0.7617696763, 0.0474867574, -0.1563763716,
    0.3720848003, 0.8263521956, 0.2093610929, 0.7097287777,
    0.2742999797, 0.1226016121, 1.1919008886, 0.7297415412,
    0.0300000000, 1.4800000000, 0.8400000000, 0.6100000000,
    -0.0300000000, 1.0600000000, 0.8700000000, 0.6200000000,
])
RIGHT_ARM = np.array([
    1.4250207510, -1.2032486238, -1.3874335815, -1.6262562338, -0.1975373010, 0.0827004930, -0.3548628622,
])
WRAP_OPEN = np.array([
    1.6652696737, 1.3619855525, -0.0716257330, -0.2252435723, 0.9020197888,
    -0.1725000035, 0.0155288455, 0.5152059593, 0.5551995313,
    -0.1944616451, -0.0778425583, 0.6967551947, 0.5554907530,
    -0.1790609070, 0.0266405468, 0.4140315121, 0.8104837816,
    -0.1597176568, 0.2116194061, 0.2372090565, 0.7507207745,
])
PINCH = np.array([
    [-0.0770208903, -0.3483505106, 0.9341946822, -161.3994288007],
    [-0.3384412105, 0.8904788910, 0.3041461683, 462.5631189406],
    [-0.9378301176, -0.2927443704, -0.1864816455, 156.3455748709],
])
RAISED = np.array([
    [0.1573285312, -0.2360480042, 0.9589207856, -182.9810109021],
    [-0.3417787468, 0.8979917310, 0.2771247720, 466.4872139974],
    [-0.9265176855, -0.3713383777, 0.0606035290, 230.9573399321],
])
CROWN = np.array([
    [0.1260725051, -0.9837199912, -0.1280652267, 1.9167660331],
    [-0.5333846122, -0.1760657626, 0.8273461807, -46.1901763022],
    [-0.8364248794, -0.0359975843, -0.5468981578, 182.0506218348],
])
PASS = np.array([
    [0.1307794271, 0.0707330250, 0.9888850189, -39.0088036656],
    [-0.0969988227, 0.9935790075, -0.0582407431, 527.8158783913],
    [-0.9866549396, -0.0883039916, 0.1368007135, 153.3347868919],
])
# fmt: on

PINCHED = PINCH_OPEN.copy()
PINCHED[[2, 3, 6, 10]] += [0.532, 0.270, 0.329, 0.370]
WRAPPED = WRAP_OPEN.copy()
# Curl the thumb around the crown with both joints. Letting the MCP do
# all the work extends the loaded PIP into its lower stop during the roll.
WRAPPED[[2, 6, 10, 14, 18]] += [0.215, 0.177, 0.170, 0.196, 0.208]
WRAPPED[[3, 7, 11, 15, 19]] += [0.175, 0.067, 0.080, 0.064, 0.066]


def translate(frame, delta):
    out = frame.copy()
    out[:, 3] += delta
    return out


def wrap(frame):
    return translate(frame[:, :3] @ CROWN, frame[:, 3])


class Arm:
    def __init__(self, robot, side):
        self.links, self.axes, self.mount = robot.arms[side]
        self.home = robot.home[side]
        self.bounds = robot.bounds[side, :7]
        self.q = self.home
        self.rows = []

    def rest(self, tick):
        self.rows.extend([self.q] * (tick - len(self.rows)))

    def joint(self, ticks, target):
        self.rows.extend(joint_spline(self.q, (ticks, target)))
        self.q = self.rows[-1]

    def fingers(self, ticks, pose):
        self.joint(ticks, np.r_[self.q[:7], pose])

    def palm(self):
        arm = forward(self.links, self.axes, self.q[:7] - self.home[:7])
        frame = (arm[-1] @ self.mount)[:3]
        frame[:, 3] = (frame[:, 3] - DESK) * 1000
        return frame

    def solve(self, frame):
        current = self.q[:7]
        chain = self.links.copy()
        angles = self.axes * (current - self.home[:7])[:, None]
        chain[:, :3, :3] = self.links[:, :3, :3] @ Rotation.from_rotvec(angles).as_matrix()
        goal = np.eye(4)
        goal[:3] = frame
        goal[:3, 3] = DESK + frame[:, 3] * 0.001
        low, high = self.bounds.T - current
        dq = reach(chain, self.axes, self.mount, low, high, goal)
        require(dq is not None, "Unreachable wrist during cap transfer")
        self.q = np.r_[current + dq, self.q[7:]]
        self.rows.append(self.q)

    def move(self, ticks, target, start=None):
        # During the roll, move the wrist around the crown. No targets or
        # transforms are ever applied to the simulated object.
        pivot = start is not None
        if not pivot:
            start = self.palm()
        rotation = Rotation.from_matrix(target[:, :3] @ start[:, :3].T).as_rotvec()
        for u in joint_spline(np.zeros(1), (ticks, [1.0])).ravel():
            r = Rotation.from_rotvec(u * rotation).as_matrix() @ start[:, :3]
            p = start[:, 3] + u * (target[:, 3] - start[:, 3])
            frame = np.column_stack((r, p))
            self.solve(wrap(frame) if pivot else frame)


def plan(robot):
    left, right = Arm(robot, 0), Arm(robot, 1)
    left.joint(110, np.r_[LEFT_ARM, PINCH_OPEN])
    left.move(48, PINCH)
    left.rest(169)
    left.fingers(32, PINCHED)
    left.rest(208)
    left.move(51, RAISED)
    left.rest(349)
    left.fingers(30, PINCH_OPEN)
    left.rest(383)
    left.move(46, translate(left.palm(), [-39, -31, 78]))
    left.joint(113, left.home)

    right.rest(163)
    right.joint(88, np.r_[RIGHT_ARM, WRAP_OPEN])
    right.move(49, wrap(PASS))
    right.rest(305)
    right.fingers(30, WRAPPED)
    right.rest(420)
    upright = np.column_stack((np.eye(3), [44, 507, 85]))
    right.move(113, upright, start=PASS)
    # Compensate for the bill pitching down in the compliant crown grip.
    level = Rotation.from_euler("x", -1.25, degrees=True).as_matrix()
    place = wrap(np.column_stack((level, [44, 507, 3.5])))
    right.move(65, place)
    right.rest(607)
    right.fingers(35, WRAP_OPEN)
    right.rest(648)
    right.move(54, translate(place, [25, -5, 109]))
    right.joint(106, right.home)
    right.rest(820)
    left.rest(len(right.rows))

    commands = np.stack([left.rows, right.rows], axis=1)
    low, high = robot.bounds.transpose(2, 0, 1)
    require(np.all((low <= commands) & (commands <= high)), "Joint limit")
    require(np.abs(np.diff(commands, axis=0)).max() * HZ / SUBSTEPS < 2, "Joint speed")
    labels = []
    for end, label in [
        (169, "Approach visor"),
        (208, "Pinch visor"),
        (259, "Raise"),
        (305, "Meet crown"),
        (335, "Wrap crown"),
        (349, "Support"),
        (383, "Release visor"),
        (420, "Separate"),
        (533, "Turn upright"),
        (607, "Lower"),
        (648, "Release crown"),
        (702, "Withdraw"),
        (820, "Settle"),
    ]:
        labels.extend([label] * (end - len(labels)))
    return list(zip(labels, commands.reshape(-1, 56), strict=True))
