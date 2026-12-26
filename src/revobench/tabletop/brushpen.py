"""Extract a brushpen by driving the 56 joints of the Public RevoTron."""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from .safety import reporting_links, require
from .verify_brushpen import (
    BODIES,
    DIGITS,
    MODELS,
    ORIGIN,
    PHASES,
    RATE,
    SIDES,
    TASK,
    verify,
)


def plan(robot):
    """Fixed-start IK in the public joint order. No body tracks are authored."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / (TASK + "_motion.usdc")))
    targets = stage.GetDefaultPrim().GetAttribute("jointTargetsRad").Get()
    q = np.asarray(targets).reshape(-1, 2, 28)
    low, high = robot.bounds.transpose(2, 0, 1)
    require(len(q) == PHASES[-1][0], "Incorrect command count")
    require(np.allclose(q[[0, -1]], robot.home, atol=1e-6), "Unexpected home pose")
    require(np.all((low <= q) & (q <= high)), "Joint limit")
    require(np.max(abs(np.diff(q, axis=0))) * 60 <= 2, "Joint speed")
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
        path.name,
        "_DIP_rubber_link/" in str(path),
    )


class ExtractBrushpen:
    robot = "tabletop_revotron"
    actions = ("Extract brushpen",)
    target = "Book + brushpen"

    def __init__(self, robot):
        from pxr import UsdUtils

        from ..physics import STEP

        require(STEP == 1 / RATE, "Expected 480 Hz PhysX")
        self.robot = robot
        self.robot_links = reporting_links(robot)
        require(
            len(self.robot_links) == 66 and robot.ids.size == 56, "Incomplete robot"
        )
        self.elbows = [robot.meta.link_names.index("Link4_" + s) for s in "LR"]
        self.palms = [robot.meta.link_names.index(s + "_hand_base_link") for s in SIDES]
        self.objs = [
            robot.stage.GetPrimAtPath("/World/Objects/" + key) for key in BODIES
        ]
        self.views = [
            robot.view.create_rigid_body_view("/Objects/" + key) for key in BODIES
        ]
        physics = UsdUtils.StageCache.Get().Find(robot.sid)
        self.masses_kg = {}
        self.materials = {}
        for key, view in zip(BODIES, self.views, strict=True):
            body = physics.GetPrimAtPath("/Objects/" + key)
            require(
                view.count == 1
                and body.GetAttribute("physics:rigidBodyEnabled").Get()
                and not body.GetAttribute("physics:kinematicEnabled").Get()
                and not body.GetAttribute("physxRigidBody:disableGravity").Get()
                and body.GetAttribute("physxRigidBody:sleepThreshold").Get() == 0
                and "PhysxContactReportAPI" in body.GetAppliedSchemas()
                and body.GetAttribute("physxContactReport:threshold").Get() == 0,
                f"Missing dynamic body or contact reports on {key}",
            )
            self.masses_kg[key] = float(view.get_masses().item())
            self.materials[key] = np.unique(
                view.get_material_properties()[0], axis=0
            ).tolist()
        self.plan = plan(robot)
        self.result = None
        self.frames = []
        self.samples = []
        self.peak = np.zeros((2, 5))
        self.drive = np.empty((1, 56), np.float32)
        self.instances = np.zeros(1, np.int32)
        self.read()

    def read(self):
        self.poses = np.stack([v.get_transforms()[0] for v in self.views])

    def show(self):
        from ..physics import show_pose

        for obj, pose in zip(self.objs, self.poses, strict=True):
            show_pose(obj, pose)

    def before_step(self):
        if self.part:
            self.sample()
        self.part += 1
        q = self.previous + (self.robot.target - self.previous) * (self.part / 8)
        self.drive[0, self.robot.ids] = q
        self.robot.hand.set_dof_position_targets(self.drive, self.instances)

    def sample(self):
        self.read()
        poses = self.poses.astype(float)
        poses[:, :3] = (poses[:, :3] - ORIGIN) * 1000
        links = self.robot.hand.get_link_transforms()[0]
        heads, data = self.robot.sim.get_contact_report()
        reports = []
        for header in heads:
            if not header.num_contact_data:
                continue
            a, ca, ra = decode(header.actor0, header.collider0)
            b, cb, rb = decode(header.actor1, header.collider1)
            kind = "soft" if ra or rb else "rigid"
            start = header.contact_data_offset
            for j in range(start, start + header.num_contact_data):
                c = data[j]
                n = c.normal
                f = abs(sum(c.impulse[k] * n[k] for k in range(3))) * RATE
                depth = -1000 * c.separation
                require(np.isfinite(f) and np.isfinite(depth), "Invalid contact")
                if f < 1e-6 and depth <= 0:
                    continue
                point = (np.array(c.position) - ORIGIN) * 1000
                reports.append((a, b, kind, f, depth, *point, *n, ca, cb))
                for obj, link in ((a, b), (b, a)):
                    if obj in BODIES and link in self.robot_links:
                        side, _, rest = link.partition("_")
                        digit = rest.partition("_")[0]
                        if side in SIDES and digit in DIGITS:
                            self.row.loads[SIDES.index(side), DIGITS.index(digit)] += (
                                f / 8
                            )
        self.samples.append(
            {
                "step": self.robot.clock,
                "poses": poses.tolist(),
                "elbow_m": float(links[self.elbows, 2].max()),
                "hand_xyzw": links[self.palms, 3:7].tolist(),
                "contacts": reports,
            }
        )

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
            "steps": self.robot.clock,
            "ticks": len(self.frames),
            "plan_ticks": len(self.plan),
            "robot_links": sorted(self.robot_links),
            "masses_kg": self.masses_kg,
            "material_properties": self.materials,
            "body_order": BODIES,
            "origin_m": ORIGIN.tolist(),
            "pose_units": "mm relative to origin, xyzw",
            "contact_fields": "actor0 actor1 kind N depth_mm x_mm y_mm z_mm nx ny nz shape0 shape1",
            "frames": [
                {"label": row.label, "loads_N": row.loads.tolist()}
                for row in self.frames
            ],
            "samples": self.samples,
        }

    def verify(self):
        return verify(self.trace())

    def run(self, sim, index):
        require(
            sim is self.robot and index == 0 and not self.frames,
            "Reset the scene first",
        )
        for _ in self.plan:
            yield self.step().label
        self.result = self.verify()
