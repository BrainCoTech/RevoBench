"""Two-handed cup scrubbing with a free ceramic mug and a free hand brush."""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from .safety import reporting_links, require, verify_motion
from .verify_scrub import DIGITS, ORIGIN, RATE, SUBSTEPS, check

SIDES = ("left", "right")
FINGERS = (*DIGITS, "palm")
OBJECTS = ("mug", "brush")

# Ticks at 60 Hz. The fitted policy only actuates the two arms and their fingers.
# The USD profile holds nominal joint angles, contact setpoints and Jacobians.
# It is data for this controller and never composed into the simulation stage.
PROFILE = (
    Path(__file__).resolve().parents[1] / "models" / "daily_tabletop_scrub_cup_interior_motion.usdc"
)
CONTACT = (488, 875)
PHASES = (
    (136, "Reach"),
    (204, "Grip handle and brace mug"),
    (380, "Lift and align"),
    (458, "Enter cup"),
    (500, "Seat bristles"),
    (861, "Scrub interior"),
    (903, "Center brush"),
    (985, "Lift clear"),
    (1160, "Return brush"),
    (1228, "Set down and release"),
    (1375, "Withdraw"),
)


@lru_cache(maxsize=1)
def _profile():
    """Load immutable feed-forward references and the local feedback maps."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(PROFILE))
    root = stage.GetDefaultPrim()

    def read(name, *shape):
        data = np.array(root.GetAttribute(name).Get(), dtype=np.float64)
        require(np.isfinite(data).all(), f"Non-finite controller coefficients for {name}")
        data.setflags(write=False)
        return data.reshape(shape)

    joints = read("jointTargetsRad", -1, 2, 28)
    n = len(joints)
    return SimpleNamespace(
        joints=joints,
        load=read("bristleLoadN", n),
        brush=read("brushJacobian", n, 7),
    )


def plan(robot):
    """Fixed-start demonstration with a force-controlled circular stroke."""
    q = _profile().joints
    low, high = robot.bounds.transpose(2, 0, 1)
    require(np.all((low <= q) & (q <= high)), "Nominal joint limit")
    require(np.max(np.abs(np.diff(q, axis=0))) * RATE < 2.0, "Nominal joint speed")
    # USD stores drive angles in degrees. The runtime exposes float32 radians.
    ulp = np.spacing(np.abs(robot.home).astype(np.float32))
    require(np.all(np.abs(q[-1] - robot.home) <= ulp), "Unexpected home pose")
    return [
        (next((label for end, label in PHASES if tick < end), "Settle"), row.ravel())
        for tick, row in enumerate(q)
    ]


@lru_cache(maxsize=512)
def decode(actor, collider):
    from pxr import PhysicsSchemaTools

    name = str(PhysicsSchemaTools.intToSdfPath(actor)).split("/")[-1]
    if name == "Table":
        return ("desk",), None, False
    if name.startswith(("left_", "right_")):
        side, zone, *_ = name.split("_")
        finger = zone if zone in FINGERS else "palm"
        pad = "_DIP_rubber_link/" in str(PhysicsSchemaTools.intToSdfPath(collider))
        return (name, side + "_" + finger, side), (SIDES.index(side), FINGERS.index(finger)), pad
    return (name,), None, False


class Scrub:
    robot = "tabletop_revotron"
    actions = ("Scrub cup interior",)
    target = "Mug + brush"

    def __init__(self, robot):
        self.robot = robot
        self.robot_links = reporting_links(robot)
        require(len(self.robot_links) == 66, "Incomplete RevoTron link set")
        self.elbows = [robot.meta.link_names.index("Link4_" + s) for s in "LR"]
        self.views = [robot.view.create_rigid_body_view("/" + name) for name in OBJECTS]
        require(all(view.count == 1 for view in self.views), "Missing mug or brush")
        self.masses_kg = [float(v.get_masses().item()) for v in self.views]
        self.objs = [robot.stage.GetPrimAtPath("/World/Objects/" + name) for name in OBJECTS]
        self.plan = plan(robot)
        self.profile = _profile()
        self.sent = np.empty((len(self.plan), SUBSTEPS, 2, 28), dtype=np.float32)
        self.actual = []
        self.load = self.integral = self.offset = self.previous = 0.0
        self.command = np.empty((1, 56), dtype=np.float32)
        self.one = np.zeros(1, np.int32)
        self.frames = []
        self.report_count = 0
        self.max_elbow = 0.0
        self.pair_depth = defaultdict(float)
        self.peak = np.zeros((2, 6))
        self.result = None
        self.read()

    def read(self):
        self.poses = np.stack([v.get_transforms()[0] for v in self.views])

    def show(self):
        from pxr import Gf

        from ..physics import matrices

        # Retain small cup rotations in the frame used for MT raycasts.
        for prim, matrix in zip(self.objs, matrices(self.poses), strict=True):
            prim.GetAttribute("xformOp:transform").Set(Gf.Matrix4d(matrix.T.tolist()))

    def before_step(self):
        """Drive joints at 480 Hz and read the preceding solver report exactly once."""
        if self.part:
            self.sample()
        t = len(self.frames)
        j = self.part
        self.part += 1
        q = self.profile.joints[t]
        if t:
            q = q + (self.profile.joints[t - 1] - q) * ((SUBSTEPS - 1 - j) / SUBSTEPS)
            # Actuate only the robot's seven right arm joints, leaving the
            # grasp and brace compliant under the stock finger drives.
            if CONTACT[0] - 3 <= t <= CONTACT[1] + 75:
                q[1, :7] += self.profile.brush[t] * self._pressure(t)
            low, high = self.robot.bounds.transpose(2, 0, 1)
            require(np.all((low <= q) & (q <= high)), "Substep drive limit")
            self.command[0, self.robot.ids] = q
            self.robot.hand.set_dof_position_targets(self.command, self.one)
        self.sent[t, j] = q

    def _pressure(self, t):
        """Bound the radial correction in mm using the last normal force in N."""
        lo, hi = CONTACT
        self.load += 0.21 * (self.previous - self.load)
        demand = self.profile.load[t]
        error = demand - self.load
        # Ramp in as the tufts meet the wall, then unwind before withdrawal.
        gate = min(1, max(0, (t - lo + 5) / 15)) * min(1, max(0, (hi + 7 - t) / 16))
        if lo - 2 <= t <= hi:
            step = gate * min(0.028, max(-0.028, error * 0.27 / SUBSTEPS))
            self.integral = min(10, max(-10, self.integral + step))
        elif t > hi:
            self.integral *= 0.989
        if t > hi + 42:
            self.integral = 0.0
        target = self.integral + 0.35 * min(demand, max(-0.85, error)) * gate
        self.offset += min(0.028, max(-0.028, (target - self.offset) * 0.25))
        return self.offset

    def sample(self):
        """Read every fetch_results(), including the final substep in step()."""
        from ..physics import STEP

        row = self.row
        self.read()
        row.poses[self.part - 1] = self.poses
        elbow = float(self.robot.hand.get_link_transforms()[0, self.elbows, 2].max())
        require(np.isfinite(elbow), "Invalid elbow pose")
        self.max_elbow = max(self.max_elbow, elbow)
        row.elbow = max(row.elbow, elbow)
        heads, data = self.robot.sim.get_contact_report()
        self.report_count += 1
        for h in heads:
            if not h.num_contact_data:
                continue
            a, ha, pa = decode(h.actor0, h.collider0)
            b, hb, pb = decode(h.actor1, h.collider1)
            if hb is not None and ha is None:
                a, b, ha, hb, pa, pb = b, a, hb, ha, pb, pa
            kind = "soft" if pa or pb else "rigid"
            key = (a[0], b[0], kind)
            hand = a[0] in self.robot_links or b[0] in self.robot_links
            wall = {a[0], b[0]} == {"brush", "mug"}
            total = 0.0
            for ci in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                c = data[ci]
                imp, n = c.impulse, c.normal
                force = abs(imp[0] * n[0] + imp[1] * n[1] + imp[2] * n[2]) / STEP
                depth = -1000 * c.separation
                require(np.isfinite(force) and np.isfinite(depth), "Invalid PhysX report")
                if force < 1e-6 and depth <= 0:
                    continue
                self.pair_depth[key] = max(self.pair_depth[key], depth)
                total += force / SUBSTEPS
                if hand or wall:
                    point = (np.asarray(c.position) - ORIGIN) * 1000
                    if wall:
                        # PhysX points from actor1 to actor0. Always store mug to brush.
                        normal = np.asarray(n) * (1 if a[0] == "brush" else -1)
                        row.wall_contacts.append((self.part, force, depth, *point, *normal))
                    else:
                        row.contacts.append((self.part, *key, force, depth, *point))
            if total:
                for x in a:
                    for y in b:
                        row.forces[x, y] += total
                if ha is not None and hb is None:
                    row.loads[ha] += total
                    if pa:
                        row.pads[a[1], b[0]] += total

        self.previous = sum(pt[1] for pt in row.wall_contacts if pt[0] == self.part)

    def step(self):
        label, _ = self.plan[len(self.frames)]
        self.part = 0
        row = self.row = SimpleNamespace(
            label=label,
            elbow=0.0,
            poses=np.empty((SUBSTEPS, 2, 7)),
            wall_contacts=[],
            contacts=[],
            loads=np.zeros((2, 6)),
            pads=defaultdict(float),
            forces=defaultdict(float),
        )
        command = self.profile.joints[len(self.frames)]
        low, high = self.robot.bounds.transpose(2, 0, 1)
        require(np.all((low <= command) & (command <= high)), "Drive limit")
        self.robot.step(command, label)
        self.sample()
        row.p = dict(zip(OBJECTS, (self.poses[:, :3] - ORIGIN) * 1000, strict=True))
        row.r = dict(zip(OBJECTS, Rotation.from_quat(self.poses[:, 3:]).as_matrix(), strict=True))
        self.actual.append(self.robot.hand.get_dof_positions()[0, self.robot.ids].copy())
        self.frames.append(row)
        self.peak = np.maximum(self.peak, row.loads)
        return row

    def verify(self):
        require(
            len(self.frames) == len(self.plan) and self.report_count == SUBSTEPS * len(self.frames),
            "Incomplete run",
        )
        motion = verify_motion(self.max_elbow, self.pair_depth, self.robot_links)
        require(
            np.allclose(self.masses_kg, [0.350, 0.064], atol=1e-6, rtol=0),
            "Runtime mass does not match the object calibration",
        )
        return {**check(self.frames), "safety": motion}

    def run(self, sim, index):
        if sim is not self.robot or index != 0 or self.frames:
            raise RuntimeError("Reset the scene first")
        for _ in self.plan:
            yield self.step().label
        self.result = self.verify()
