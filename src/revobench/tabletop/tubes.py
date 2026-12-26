"""Right-handed exchange of two free tubes using the fourth hole as a buffer."""

from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .safety import reporting_links, require
from .verify_tubes import BODIES, DIGITS, RATE, SUBSTEPS, TASK, verify


def plan(robot):
    from pxr import Usd

    path = Path(__file__).parents[1] / "models" / (TASK + "_motion.usdc")
    root = Usd.Stage.Open(str(path))
    prim = root.GetDefaultPrim()
    q = np.asarray(prim.GetAttribute("jointTargetsRad").Get()).reshape(-1, 2, 28)
    labels = prim.GetAttribute("phases").Get()
    durations = prim.GetAttribute("ticks").Get()
    low, high = robot.bounds.transpose(2, 0, 1)
    require(np.all((low <= q) & (q <= high)), "Joint limit")
    require(np.max(abs(np.diff(q, axis=0))) * RATE / SUBSTEPS <= 2, "Joint speed")
    require(np.allclose(q[:, 0], robot.home[0], atol=1e-6), "Left hand moved")
    require(np.allclose(q[[0, -1]], robot.home, atol=1e-6), "Home pose")
    return list(
        zip(np.repeat(labels, durations).tolist(), q.reshape(-1, 56), strict=True)
    )


@lru_cache(maxsize=2048)
def decode(actor, collider):
    from pxr import PhysicsSchemaTools

    name = PhysicsSchemaTools.intToSdfPath(actor).name
    path = PhysicsSchemaTools.intToSdfPath(collider)
    return (
        "desk" if name == "Table" else name,
        "_DIP_rubber_link/" in str(path),
        path.name,
    )


class SwapTubes:
    robot = "tabletop_revotron"
    actions = ("Swap tubes",)
    target = "Sample tubes"

    def __init__(self, robot):
        from pxr import UsdUtils

        self.robot = robot
        self.robot_links = reporting_links(robot)
        require(
            len(self.robot_links) == 66 and robot.ids.size == 56, "Incomplete RevoTron"
        )
        self.elbows = [robot.meta.link_names.index("Link4_" + s) for s in "LR"]
        self.palm = robot.meta.link_names.index("right_hand_base_link")
        self.bodies = []
        self.objs = []
        self.masses_kg = {}
        self.materials = {}
        physics = UsdUtils.StageCache.Get().Find(robot.sid)
        for key in BODIES:
            path = "/Objects/" + key
            view = robot.view.create_rigid_body_view(path)
            prim = physics.GetPrimAtPath(path)
            require(
                view.count == 1
                and prim.GetAttribute("physics:rigidBodyEnabled").Get()
                and not prim.GetAttribute("physics:kinematicEnabled").Get()
                and not prim.GetAttribute("physxRigidBody:disableGravity").Get()
                and prim.GetAttribute("physxRigidBody:sleepThreshold").Get() == 0
                and "PhysxContactReportAPI" in prim.GetAppliedSchemas()
                and prim.GetAttribute("physxContactReport:threshold").Get() == 0,
                "Missing free body or contact reports for " + key,
            )
            self.bodies.append(view)
            self.objs.append(robot.stage.GetPrimAtPath("/World" + path))
            self.masses_kg[key] = view.get_masses().item()
            self.materials[key] = np.unique(
                view.get_material_properties()[0], axis=0
            ).tolist()
        self.plan = plan(robot)
        self.drive = np.empty((1, 56), np.float32)
        self.instances = np.array([0], np.int32)
        self.frames = []
        self.samples = []
        self.result = None
        self.peak = np.zeros((2, 5))
        self.read()

    def read(self):
        self.poses = np.stack([body.get_transforms()[0] for body in self.bodies])

    def show(self):
        from ..physics import show_pose

        for prim, pose in zip(self.objs, self.poses, strict=True):
            show_pose(prim, pose)

    def before_step(self):
        if self.part:
            self.sample()
        self.part += 1
        # Linear interpolation between two 60 Hz targets on the stock joint drives.
        q = self.previous + (self.robot.target - self.previous) * (self.part / SUBSTEPS)
        self.drive[0, self.robot.ids] = q
        self.robot.hand.set_dof_position_targets(self.drive, self.instances)

    def sample(self):
        from ..physics import STEP

        require(STEP == 1 / RATE, "Unexpected physics rate")
        self.read()
        links = self.robot.hand.get_link_transforms()[0]
        heads, points = self.robot.sim.get_contact_report()
        reports = []
        for h in heads:
            if not h.num_contact_data:
                continue
            a, pa, ca = decode(h.actor0, h.collider0)
            b, pb, cb = decode(h.actor1, h.collider1)
            kind = "soft" if pa or pb else "rigid"
            for j in range(
                h.contact_data_offset, h.contact_data_offset + h.num_contact_data
            ):
                c = points[j]
                n = c.normal
                force = abs(sum(c.impulse[k] * n[k] for k in range(3))) / STEP
                depth = -1000 * c.separation
                if force < 1e-6 and depth <= 0:
                    continue
                reports.append((a, b, ca, cb, kind, force, depth, *c.position, *n))
                for link in (a, b):
                    if link.startswith("right_") and link.split("_")[1] in DIGITS:
                        self.row.loads[1, DIGITS.index(link.split("_")[1])] += (
                            force / SUBSTEPS
                        )
        self.samples.append(
            {
                "step": self.robot.clock,
                "poses": self.poses.tolist(),
                "elbow_m": float(links[self.elbows, 2].max()),
                "palm": links[self.palm].tolist(),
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
            "ticks": len(self.frames),
            "plan_ticks": len(self.plan),
            "robot_links": sorted(self.robot_links),
            "masses_kg": self.masses_kg,
            "materials": self.materials,
            "bodies": BODIES,
            "poses": "world m, xyzw",
            "contacts": "actor0 actor1 collider0 collider1 kind force_N depth_mm x_m y_m z_m nx ny nz",
            "samples": self.samples,
        }

    def run(self, sim, index):
        require(
            sim is self.robot and index == 0 and not self.frames,
            "Reset the scene first",
        )
        for _ in self.plan:
            yield self.step().label
        self.result = verify(self.trace())
