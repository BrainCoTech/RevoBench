"""Unscrew a three-start bayonet closure using only RevoTron position drives."""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from .safety import reporting_links, require
from .unscrew_motion import plan
from .verify_unscrew import BODIES, DIGITS, HZ, SIDES, SUBSTEPS


@lru_cache(maxsize=512)
def decode(actor, collider):
    from pxr import PhysicsSchemaTools

    name = PhysicsSchemaTools.intToSdfPath(actor).name
    path = PhysicsSchemaTools.intToSdfPath(collider)
    return "desk" if name == "Table" else name, path.name, "_DIP_rubber_link/" in str(path)


class Unscrew:
    robot = "tabletop_revotron"
    actions = ("Unscrew bottle cap",)
    target = "Bottle + cap"

    def __init__(self, robot):
        from pxr import UsdPhysics, UsdUtils

        from ..physics import STEP

        require(STEP == 1 / HZ and robot.ids.size == 56, "Unexpected physics setup")
        self.robot = robot
        self.robot_links = reporting_links(robot)
        require(len(self.robot_links) == 66, "Incomplete robot reporting")
        physics = UsdUtils.StageCache.Get().Find(robot.sid)
        for p in physics.Traverse():
            if p.IsA(UsdPhysics.Joint):
                for key in ("body0", "body1"):
                    targets = p.GetRelationship("physics:" + key).GetTargets()
                    require(
                        not any(t.pathString.startswith("/Objects/") for t in targets),
                        "Unexpected object joint",
                    )
        self.views, self.objs = [], []
        for name in BODIES:
            path = "/Objects/" + name
            body = robot.view.create_rigid_body_view(path)
            prim = physics.GetPrimAtPath(path)
            require(
                body.count == 1
                and prim.GetAttribute("physics:rigidBodyEnabled").Get()
                and not prim.GetAttribute("physics:kinematicEnabled").Get()
                and not prim.GetAttribute("physxRigidBody:disableGravity").Get()
                and prim.GetAttribute("physxRigidBody:sleepThreshold").Get() == 0
                and "PhysxContactReportAPI" in prim.GetAppliedSchemas()
                and prim.GetAttribute("physxContactReport:threshold").Get() == 0,
                "Missing free body or reports for " + name,
            )
            self.views.append(body)
            self.objs.append(robot.stage.GetPrimAtPath("/World" + path))
        self.masses_kg = [v.get_masses().item() for v in self.views]
        self.materials = [
            np.unique(v.get_material_properties()[0], axis=0).tolist() for v in self.views
        ]
        self.plan = plan(robot)
        self.frames = []
        self.result = None
        self.peak = np.zeros((2, 5))
        self.drive = np.empty((1, 56), np.float32)
        self.instances = np.zeros(1, np.int32)
        self.contacts, self.links, self.samples = [], [], []
        self.poses = self.read()

    def read(self):
        return np.stack([body.get_transforms()[0] for body in self.views])

    def show(self):
        from pxr import Gf

        from ..physics import matrices

        for prim, matrix in zip(self.objs, matrices(self.poses), strict=True):
            prim.GetAttribute("xformOp:transform").Set(Gf.Matrix4d(matrix.T.tolist()))

    def before_step(self):
        if self.part:
            self.sample()
        self.part += 1
        q = self.previous + (self.robot.target - self.previous) * (self.part / SUBSTEPS)
        self.drive[0, self.robot.ids] = q
        self.robot.hand.set_dof_position_targets(self.drive, self.instances)

    def sample(self):
        self.poses = self.read()
        self.samples.append(self.poses)
        self.links.append(self.robot.hand.get_link_transforms()[0].copy())
        step = self.robot.clock
        require(step == len(self.samples), "Non-consecutive PhysX samples")
        heads, data = self.robot.sim.get_contact_report()
        for h in heads:
            if not h.num_contact_data:
                continue
            a, key_a, pad_a = decode(h.actor0, h.collider0)
            b, key_b, pad_b = decode(h.actor1, h.collider1)
            kind = "soft" if pad_a or pad_b else "rigid"
            start = h.contact_data_offset
            for j in range(start, start + h.num_contact_data):
                c = data[j]
                force = abs(sum(c.impulse[k] * c.normal[k] for k in range(3))) * HZ
                depth = -1000 * c.separation
                if force < 1e-6 and depth <= 0:
                    continue
                self.contacts.append(
                    (step, a, b, kind, force, depth, key_a, key_b, *c.position, *c.normal)
                )
                link = b if a in BODIES else a
                parts = link.split("_")
                if parts[0] in SIDES and parts[1] in DIGITS:
                    self.row.loads[SIDES.index(parts[0]), DIGITS.index(parts[1])] += (
                        force / SUBSTEPS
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
        return label

    def trace(self):
        return {
            "poses": np.stack(self.samples),
            "links": np.stack(self.links),
            "names": list(self.robot.meta.link_names),
            "contacts": self.contacts,
            "masses": self.masses_kg,
            "materials": self.materials,
            "steps": self.robot.clock,
        }

    def run(self, sim, index):
        from .verify_unscrew import verify

        require(sim is self.robot and index == 0 and not self.frames, "Reset the scene first")
        for _ in self.plan:
            yield self.step()
        self.result = verify(**self.trace())
