"""Build a freestanding ramp, then release a golf ball above the high end."""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from .safety import reporting_links, require
from .verify_book_ramp import (
    BODIES,
    DIGITS,
    MODELS,
    PHASES,
    RATE,
    SIDES,
    TASK,
    verify,
)


def plan(robot):
    """Load only RevoTron joint commands. Object poses come from PhysX."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / f"{TASK}_motion.usdc"))
    motion = stage.GetDefaultPrim()
    q = np.asarray(motion.GetAttribute("jointTargetsRad").Get()).reshape(-1, 2, 28)
    low, high = robot.bounds.transpose(2, 0, 1)
    require(motion.GetAttribute("tickHz").Get() == 60, "Wrong command frequency")
    require(q.shape == (PHASES[-1][0], 2, 28) and np.all((low <= q) & (q <= high)), "Joint limit")
    require(np.allclose(q[0], robot.home, atol=1e-6), "Unexpected start pose")
    require(np.allclose(q[-120:], robot.home, atol=1e-6), "Return home and hold for 2 s")
    require(np.max(np.abs(np.diff(q, axis=0))) * 60 < 2, "Joint speed")
    return [
        (next(label for stop, label in PHASES if i < stop), pose.ravel())
        for i, pose in enumerate(q)
    ]


@lru_cache(maxsize=256)
def decode(actor, collider):
    from pxr import PhysicsSchemaTools

    name = PhysicsSchemaTools.intToSdfPath(actor).name
    path = PhysicsSchemaTools.intToSdfPath(collider)
    return (
        "desk" if name == "Table" else name,
        "_DIP_rubber_link/" in str(path),
        path.name,
    )


class BookRampBall:
    robot = "tabletop_revotron"
    actions = ("Build ramp and roll",)
    target = "Book + golf ball"

    def __init__(self, robot):
        from pxr import UsdUtils

        from ..physics import STEP

        require(STEP == 1 / RATE, "Expected 480 Hz PhysX")
        self.robot = robot
        self.robot_links = reporting_links(robot)
        require(
            len(self.robot_links) == 66 and len(robot.meta.dof_names) == 56, "Incomplete RevoTron"
        )
        robot.set_hand_friction(0.95, 0.85)
        self.elbows = [robot.meta.link_names.index("Link4_" + s) for s in "LR"]
        self.palms = [robot.meta.link_names.index(s + "_hand_base_link") for s in SIDES]
        self.views = [robot.view.create_rigid_body_view("/Objects/" + b) for b in BODIES]
        self.objs = [robot.stage.GetPrimAtPath("/World/Objects/" + b) for b in BODIES]
        private = UsdUtils.StageCache.Get().Find(robot.sid)
        self.masses_kg = {}
        self.materials = []
        self.hand_materials = np.unique(robot.hand.get_material_properties().reshape(-1, 3), axis=0)
        for name, view in zip(BODIES, self.views, strict=True):
            prim = private.GetPrimAtPath("/Objects/" + name)
            require(
                view.count == 1
                and prim.GetAttribute("physics:rigidBodyEnabled").Get()
                and not prim.GetAttribute("physics:kinematicEnabled").Get()
                and not prim.GetAttribute("physxRigidBody:disableGravity").Get()
                and prim.GetAttribute("physxRigidBody:sleepThreshold").Get() == 0
                and "PhysxContactReportAPI" in prim.GetAppliedSchemas()
                and prim.GetAttribute("physxContactReport:threshold").Get() == 0,
                "Missing dynamic body or contact reporting for " + name,
            )
            self.masses_kg[name] = view.get_masses().item()
            material = np.unique(view.get_material_properties()[0], axis=0)
            require(len(material) == 1, "Unexpected mixed material")
            self.materials.append(material[0])
        self.plan = plan(robot)
        self.result = None
        self.frames = []
        self.peak = np.zeros((2, 5))
        self.drive = np.empty((1, 56), np.float32)
        self.instances = np.array([0], np.int32)
        count = len(self.plan) * 8
        self.steps = np.zeros(count, np.int32)
        self.joints = np.empty((count, 2, 28), np.float32)
        self.poses = np.empty((count, len(BODIES), 7), np.float32)
        self.ball_velocity = np.empty((count, 6), np.float32)
        self.hands = np.empty((count, 2, 7), np.float32)
        self.elbow_z = np.empty((count, 2), np.float32)
        self.pairs = {}
        self.contacts = []

    def show(self):
        from pxr import Gf

        from ..physics import matrices

        if not self.robot.clock:
            return
        # Preserve small rotations near alignment. A float orient op can round
        # the real component to one and lose the last fraction of a degree.
        transforms = matrices(self.poses[self.robot.clock - 1])
        for obj, matrix in zip(self.objs, transforms, strict=True):
            obj.GetAttribute("xformOp:transform").Set(Gf.Matrix4d(matrix.T.tolist()))

    def before_step(self):
        if self.part:
            self.sample()
        self.part += 1
        # Interpolate only the commanded robot joints between 60 Hz knots.
        q = self.previous + (self.robot.target - self.previous) * (self.part / 8)
        self.drive[0, self.robot.ids] = q
        self.robot.hand.set_dof_position_targets(self.drive, self.instances)

    def sample(self):
        """Record every fetch_results, including the last substep of each tick."""
        step = self.robot.clock
        i = step - 1
        self.steps[i] = step
        self.joints[i] = self.robot.hand.get_dof_positions()[0, self.robot.ids]
        for row, view in zip(self.poses[i], self.views, strict=True):
            row[:] = view.get_transforms()[0]
        self.ball_velocity[i] = self.views[-1].get_velocities()[0]
        links = self.robot.hand.get_link_transforms()[0]
        self.hands[i] = links[self.palms]
        self.elbow_z[i] = links[self.elbows, 2]
        heads, data = self.robot.sim.get_contact_report()
        for h in heads:
            if not h.num_contact_data:
                continue
            a, pa, sa = decode(h.actor0, h.collider0)
            b, pb, sb = decode(h.actor1, h.collider1)
            key = (a, b, "soft" if pa or pb else "rigid", sa, sb)
            link = a if pa else b if pb else None
            for j in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                c = data[j]
                normal = c.normal
                force = abs(sum(c.impulse[k] * normal[k] for k in range(3))) * RATE
                depth = -1000 * c.separation
                if force < 1e-6 and depth <= 0:
                    continue
                pair = self.pairs.setdefault(key, len(self.pairs))
                self.contacts.append((step, pair, force, depth, *normal, *c.position))
                if link and ("ramp" in (a, b) or "golf" in (a, b)):
                    side, digit, *_ = link.split("_")
                    self.row.loads[SIDES.index(side), DIGITS.index(digit)] += force / 8

    def step(self):
        label, q = self.plan[len(self.frames)]
        self.row = SimpleNamespace(label=label, loads=np.zeros((2, 5)))
        self.previous = self.robot.target.copy()
        self.part = 0
        self.robot.step(q.reshape(2, 28), label)
        self.sample()
        self.frames.append(self.row)
        self.peak = np.maximum(self.peak, self.row.loads)
        return self.row

    def trace(self):
        return {
            "task": TASK,
            "rate_hz": RATE,
            "steps": self.steps,
            "joints_rad": self.joints,
            "home_rad": self.robot.home,
            "ticks": len(self.frames),
            "plan_ticks": len(self.plan),
            "robot_links": sorted(self.robot_links),
            "body_order": BODIES,
            "masses_kg": list(self.masses_kg.values()),
            "hand_materials": self.hand_materials,
            "materials": self.materials,
            "poses_m_xyzw": self.poses,
            "ball_velocity": self.ball_velocity,
            "hands_m_xyzw": self.hands,
            "elbow_m": self.elbow_z,
            "pairs": list(self.pairs),
            "contacts": np.asarray(self.contacts),
            "contact_fields": "step pair normal_N depth_mm nx ny nz x_m y_m z_m",
        }

    def run(self, sim, index):
        require(sim is self.robot and index == 0 and not self.frames, "Reset the scene first")
        for _ in self.plan:
            yield self.step().label
        self.result = verify(self.trace())
