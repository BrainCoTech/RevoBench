"""Lift a free drill, centre its bit over the gauge and stand it back on its battery."""

from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from .tabletop.safety import reporting_links, require, verify_hand_posture, verify_motion

# Left arm, radians. Reach the handle from behind, preserving wrist clearance.
HIGH = (1.922344183, -1.478480799, -1.468555299, -1.942028125, 0.112778808, -0.053052430, 1.082131827)
READY = (1.873475751, -1.505590081, -1.470110940, -1.631828556, 0.137451197, -0.311257913, 1.104814399)
GRIP = (1.478858839, -1.540703455, -1.483962409, -1.252627414, 0.128440915, -0.299138190, 1.068950970)
LIFT = (1.514085448, -1.541008480, -1.502514576, -1.709383066, 0.126576787, 0.117076063, 0.998407815)
ABOVE = (0.612230493, -1.245040997, -1.126352957, -1.479542411, 0.832074258, 0.092112268, -1.263037369)

# The four MPR angles stay spread throughout the approach and closure.
# Thumb opposite the middle finger, index at the trigger, little above the battery.
CONTACT = np.array([
    1.678520279, 1.204240702, 0.426436507, 0.272703581, 0.512539817,
    -0.172077997, 0.698614251, 0.475421003, 0.446688046,
    -0.340964776, 0.524932636, 1.230937436, 0.158050594,
    -0.434279879, 0.418018101, 1.340172270, 0.359985681,
    -0.517852378, 0.262165926, 1.417255326, 0.261343253,
])
OPEN = CONTACT.copy()
OPEN[[2, 3, 4, 6, 10, 14, 18]] -= [0.07, 0.13, 0.02, 0.205, 0.23, 0.23, 0.24]
# Preload the joint drives only after the finger pads straddle the grip.
HOLD = CONTACT.copy()
HOLD[2:5] += [0.539500000, 0.747000000, 0.062250000]
HOLD[6:8] += [0.313740000, 0.476212500]
HOLD[10:12] += [0.166000000, 0.311250000]
HOLD[14:16] += [0.145250000, 0.228250000]
HOLD[18:20] += [0.087150000, 0.124500000]

TIP = np.array([-0.212, 0.1015, 0.032])
DOWN = np.array([0., 0., -1.])
HEIGHT = 0.055
HZ = 480
SUBSTEPS = HZ // 60
DIGITS = ("thumb", "index", "middle", "ring", "little")
SUPPORT = tuple(f"left_{digit}_DIP_Link" for digit in DIGITS) + ("Table",)


def target(home, arm, fingers):
    q = home.copy()
    q[0, :7] = arm
    q[0, 7:] = fingers
    return q


def pose(body):
    transform = body.get_transforms()[0]
    return transform[:3].copy(), Rotation.from_quat(transform[3:])


@lru_cache(maxsize=512)
def collider(actor, shape):
    from pxr import PhysicsSchemaTools

    path = PhysicsSchemaTools.intToSdfPath
    return path(actor).name, "_DIP_rubber_link/" in str(path(shape))


def check_alignment(drill, board):
    """Measure the pilot point in the moving board frame, including its height."""
    tool = Rotation.from_quat(drill[:, 3:])
    inverse = Rotation.from_quat(board[:, 3:]).inv()
    tip = inverse.apply(drill[:, :3] - board[:, :3] + tool.apply(TIP))
    axis = inverse.apply(tool.apply([-1, 0, 0]))
    error = np.linalg.norm(tip + HEIGHT * DOWN, axis=1).max()
    require(len(tip) >= 2 * HZ, "Incomplete alignment hold")
    require(error < 0.002 and (axis @ DOWN).min() > np.cos(np.deg2rad(2)), "Missed gauge")
    require(np.ptp(tip, axis=0).max() < 0.001, "Unsteady bit")
    return float(error * 1000)


def check_release(drill, palm, load, rest, speed):
    pos = drill[:, :3]
    up = Rotation.from_quat(drill[:, 3:]).apply([0, 1, 0])
    require(len(pos) >= 2 * HZ, "Incomplete release hold")
    require(
        (np.linalg.norm(pos[:, :2] - rest[:2], axis=1) < 0.025).all()
        and (abs(pos[:, 2] - rest[2]) < 0.015).all()
        and (up[:, 2] > np.cos(np.deg2rad(10))).all(),
        "Drill did not stand upright at its starting position",
    )
    require(
        (load[:, :5] == 0).all() and (load[:, 5] > 0).all()
        and (np.linalg.norm(pos - palm[:, :3], axis=1) > 0.2).all(),
        "Drill is not free on the table",
    )
    span = np.ptp(pos, axis=0).max()
    require(span < 0.003 and max(speed) < 0.02, "Drill still moving")
    return float(span * 1000)


class PowerDrill:
    robot = "tabletop_revotron"
    actions = ("Pick Up Drill", "Align", "Put Back")
    target = "power_drill"

    def __init__(self, sim):
        from .physics import STEP

        require(STEP == 1 / HZ, "Expected 480 Hz PhysX")
        self.robot_links = reporting_links(sim)
        require(len(self.robot_links) == 66, "Incomplete RevoTron link coverage")
        self.elbows = [sim.meta.link_names.index(f"Link4_{side}") for side in ("L", "R")]
        self.palm = sim.meta.link_names.index("left_hand_base_link")
        self.elbow = 0.0
        self.depths = {}
        self.tools, self.boards, self.palms = [], [], []
        self.loads, self.speeds = [], []
        self.result = {}
        self.sim = sim
        self.drill = sim.view.create_rigid_body_view("/power_drill")
        self.board = sim.view.create_rigid_body_view("/drill_board")
        self.obj = sim.stage.GetPrimAtPath("/World/Objects/power_drill")
        self.mark = sim.stage.GetPrimAtPath("/World/Objects/drill_board")
        self.previous = sim.home.copy()
        self.drive = np.empty((1, 56), dtype=np.float32)
        self.instance = np.zeros(1, np.int32)

    def show(self):
        from .physics import show_pose

        show_pose(self.obj, self.drill.get_transforms()[0])
        show_pose(self.mark, self.board.get_transforms()[0])

    def before_step(self):
        sim = self.sim
        # Interpolate only the drives between 60 Hz commands. The drill and
        # board are free rigid bodies throughout all three actions.
        part = sim.clock % SUBSTEPS + 1
        if part > 1:
            self.sample()
        self.drive[0, sim.ids] = self.previous + (sim.target - self.previous) * (part / SUBSTEPS)
        sim.hand.set_dof_position_targets(self.drive, self.instance)
        if part == SUBSTEPS:
            self.previous = sim.target

    def sample(self):
        """Read the last solver substep once, including the final one in a tick."""
        sim = self.sim
        require(sim.clock == len(self.tools) + 1, "Missing PhysX substep")
        links = sim.hand.get_link_transforms()[0]
        self.elbow = max(self.elbow, links[self.elbows, 2].max())
        self.palms.append(links[self.palm].copy())
        self.tools.append(self.drill.get_transforms()[0].copy())
        self.boards.append(self.board.get_transforms()[0].copy())
        self.speeds.append(np.linalg.norm(self.drill.get_velocities()[0, :3]))
        load = np.zeros(6)  # thumb through little finger, then battery support
        heads, data = sim.sim.get_contact_report()
        for h in heads:
            if not h.num_contact_data:
                continue
            a, pad_a = collider(h.actor0, h.collider0)
            b, pad_b = collider(h.actor1, h.collider1)
            pair = (a, b, "soft" if pad_a or pad_b else "rigid")
            start = h.contact_data_offset
            for i in range(start, start + h.num_contact_data):
                c = data[i]
                force = abs(sum(c.impulse[k] * c.normal[k] for k in range(3))) * HZ
                depth = -1000 * c.separation
                if force < 1e-6 and depth <= 0:
                    continue
                self.depths[pair] = max(self.depths.get(pair, 0), depth)
                if "drill_board" in (a, b):
                    require("Table" in (a, b), "Contact with gauge")
                if self.target in (a, b):
                    link = b if a == self.target else a
                    require(link in SUPPORT, f"Unexpected drill contact with {link}")
                    load[SUPPORT.index(link)] += force
        self.loads.append(load)

    def check_grip(self):
        grip = slice(self.grasp, self.sim.clock)
        load = np.asarray(self.loads[grip])[:, :5]
        require(
            (load[:, 0] > 0.5).all() and ((load[:, 1:] > 0.5).sum(axis=1) >= 2).all(),
            "Lost opposing finger contact",
        )
        # Local +Y runs from the battery to the motor, including when the bit
        # points down. The thumb web should remain on the motor end.
        axis = Rotation.from_quat(np.asarray(self.tools[grip])[:, 3:]).apply([0, 1, 0])
        posture = verify_hand_posture(
            np.asarray(self.palms[grip])[:, 3:], "left",
            min_inward=None, min_overhand=None, tool_axes=axis, min_web_cos=0.95,
        )
        self.result["min_web_cos"] = posture["min_web_cos"]

    def pickup(self, sim):
        back = sim.shift(sim.home, [[0, -0.1, 0.038], [0, 0, 0]])
        yield from sim.move(back, 54, "Clearing chuck")
        yield from sim.move(target(sim.home, HIGH, OPEN), 68, "Opening hand")
        yield from sim.move(target(sim.home, READY, OPEN), 46, "Lowering wrist")
        self.rest, self.upright = pose(self.drill)
        yield from sim.move(target(sim.home, GRIP, OPEN), 83, "Reaching around handle")
        yield from sim.move(target(sim.home, GRIP, CONTACT), 52, "Wrapping fingers")
        yield from sim.move(target(sim.home, GRIP, HOLD), 48, "Securing grip")
        self.grasp = sim.clock
        yield from sim.move(sim.target, 12, "Checking grip")
        yield from sim.move(target(sim.home, LIFT, HOLD), 90, "Lifting")
        yield from sim.move(sim.target, 10, "Checking lift")
        self.check_grip()
        require(pose(self.drill)[0][2] - self.rest[2] > 0.075, "Drill slipped")

    def correct(self, point, goal, turn, ticks, label):
        # Rotate the palm around the measured drill point, then translate it.
        sim = self.sim
        radius = sim.palms(sim.target)[0, :3, 3] - point
        delta = goal - point + turn.apply(radius) - radius
        q = sim.shift(sim.target, [delta, [0, 0, 0]], [turn.as_rotvec(), [0, 0, 0]])
        yield from sim.move(q, ticks, label)

    def aim(self):
        pos, rotation = pose(self.drill)
        center, board = pose(self.board)
        tip = pos + rotation.apply(TIP)
        axis = rotation.apply([-1, 0, 0])
        down = board.apply(DOWN)
        return tip, center - HEIGHT * down, Rotation.align_vectors(down, axis)[0]

    def align(self, sim):
        yield from sim.move(target(sim.home, ABOVE, HOLD), 146, "Turning bit down")
        for ticks in (44, 32, 24, 18):
            tip, goal, turn = self.aim()
            yield from self.correct(tip, goal, turn, ticks, "Centering bit")
        start = sim.clock
        yield from sim.move(sim.target, 120, "Holding at 55 mm")
        self.check_grip()
        self.result["max_tip_error_mm"] = check_alignment(
            np.asarray(self.tools[start:]), np.asarray(self.boards[start:])
        )

    def put_back(self, sim):
        yield from sim.move(target(sim.home, ABOVE, HOLD), 46, "Clearing gauge")
        yield from sim.move(target(sim.home, LIFT, HOLD), 150, "Returning upright")
        yield from sim.move(sim.target, 18, "Checking grip")
        # Touch down on the front edge of the battery. This small pitch
        # keeps the palm facing down as the weight comes off the fingers.
        tilt = Rotation.from_rotvec([-0.072, 0.035, 0])
        for height, ticks in ((0.040, 74), (0.007, 52), (0.0045, 28)):
            pos, rot = pose(self.drill)
            goal = self.rest + [0, 0, height]
            turn = tilt * self.upright * rot.inv()
            yield from self.correct(pos, goal, turn, ticks, "Setting down")
        self.check_grip()
        # Ease the drives toward measured flexion before opening the hand.
        release = sim.shift(sim.target, [[0.001, -0.006, -0.002], [0, 0, 0]])
        release[0, 7:] = sim.hand.get_dof_positions()[0, sim.ids[0, 7:]]
        release[0, 9:11] -= [0.04, 0.05]
        yield from sim.move(release, 38, "Unloading fingers")
        spread = sim.shift(sim.target, [[0.001, -0.022, -0.002], [0, 0, 0]])
        spread[0, 7:] = OPEN
        yield from sim.move(spread, 23, "Releasing")
        yield from sim.move(target(sim.home, READY, OPEN), 111, "Withdrawing")
        yield from sim.move(target(sim.home, HIGH, OPEN), 46, "Raising wrist")
        relaxed = sim.target.copy()
        relaxed[0, 7:] = sim.home[0, 7:]
        yield from sim.move(relaxed, 55, "Relaxing fingers")
        start = sim.clock
        yield from sim.move(sim.target, 120, "Checking release")
        self.result["rest_span_mm"] = check_release(
            np.asarray(self.tools[start:]), np.asarray(self.palms[start:]),
            np.asarray(self.loads[start:]), self.rest, self.speeds[start:],
        )

    def run(self, sim, index):
        for label in (self.pickup, self.align, self.put_back)[index](sim):
            self.sample()
            yield label
        self.result.update(verify_motion(self.elbow, self.depths, self.robot_links, worktops=("Table",)))
        posture = verify_hand_posture(
            np.asarray(self.palms)[:, 3:], "left", min_inward=None, min_overhand=None,
        )
        self.result.update(max_palm_z=posture["max_palm_z"], substeps=sim.clock)
