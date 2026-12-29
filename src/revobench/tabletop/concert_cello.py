"""60 Hz RevoTron drives, with per-solver-step evidence for cello acoustics."""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from .safety import reporting_links, require

BODIES = ("cello", "cello_bow")
DIGITS = ("thumb", "index", "middle", "ring", "little")
CONTACT = np.dtype(
    [
        ("step", "i4"),
        ("a", "U40"),
        ("b", "U40"),
        ("ca", "U48"),
        ("cb", "U48"),
        ("soft", "?"),
        ("force", "f4"),
        ("depth", "f4"),
        ("point", "f4", 3),
        ("normal", "f4", 3),
    ]
)


@lru_cache(maxsize=512)
def decode(actor, collider):
    from pxr import PhysicsSchemaTools

    name = PhysicsSchemaTools.intToSdfPath(actor).name
    path = PhysicsSchemaTools.intToSdfPath(collider)
    return name, path.name, "_DIP_rubber_link/" in str(path)


class ConcertCello:
    robot = "tabletop_revotron"
    actions = ("Bach · BWV 1007",)
    target = "Cello + bow"

    def __init__(self, robot):
        from pxr import UsdUtils

        from ..physics import STEP
        from .concert_cello_motion import BowPressure, plan
        from .verify_concert_cello import audit_stage

        self.robot = robot
        self.robot_links = reporting_links(robot)
        require(
            len(self.robot_links) == 66 and STEP == 1 / 480 and robot.ids.size == 56,
            "Unexpected RevoTron setup",
        )
        stage = UsdUtils.StageCache.Get().Find(robot.sid)
        audit_stage(stage)
        self.views, self.objects = [], []
        for name in BODIES:
            path = "/Objects/" + name
            prim = stage.GetPrimAtPath(path)
            body = robot.view.create_rigid_body_view(path)
            require(
                body.count == 1
                and prim.GetAttribute("physics:rigidBodyEnabled").Get()
                and not prim.GetAttribute("physics:kinematicEnabled").Get()
                and not prim.GetAttribute("physxRigidBody:disableGravity").Get()
                and prim.GetAttribute("physxRigidBody:sleepThreshold").Get() == 0
                and prim.GetAttribute("physxContactReport:threshold").Get() == 0,
                f"Invalid dynamic body {name}",
            )
            self.views.append(body)
            self.objects.append(robot.stage.GetPrimAtPath("/World" + path))
        self.masses_kg = [v.get_masses().item() for v in self.views]
        self.frames, self.links, self.samples, self.contacts = [], [], [], []
        self.peak = np.zeros((2, 5))
        self.result = None
        self.poses = self.read()
        self.drive = np.empty((1, 56), np.float32)
        self.ids = np.zeros(1, np.int32)
        materials = robot.hand.get_material_properties()
        materials[..., :2] = np.minimum(materials[..., :2], (0.95, 0.85))
        robot.hand.set_material_properties(materials, self.ids)
        q, self.plan = plan(robot)
        self.bow_pressure = BowPressure(robot)
        # Fixed-start performance. Initialize only the 56 robot joints, once,
        # in playing position. Both instrument bodies start from the USD.
        self.drive[0, robot.ids] = q
        robot.hand.set_dof_positions(self.drive, self.ids)
        robot.hand.set_dof_position_targets(self.drive, self.ids)
        robot.target = q.copy()

    def read(self):
        return np.stack([body.get_transforms()[0] for body in self.views])

    def show(self):
        from pxr import Gf

        from ..physics import matrices

        for obj, t in zip(self.objects, matrices(self.poses), strict=True):
            obj.GetAttribute("xformOp:transform").Set(Gf.Matrix4d(t.T.tolist()))

    def before_step(self):
        if self.part:
            self.sample()
        self.part += 1
        self.drive[0, self.robot.ids] = self.previous + (self.robot.target - self.previous) * (
            self.part / 8
        )
        self.robot.hand.set_dof_position_targets(self.drive, self.ids)

    def sample(self):
        self.poses = self.read()
        self.samples.append(self.poses)
        self.links.append(self.robot.hand.get_link_transforms()[0].copy())
        step = self.robot.clock - 1
        require(step + 1 == len(self.links), "Missing substep")
        heads, data = self.robot.sim.get_contact_report()
        for h in heads:
            if not h.num_contact_data:
                continue
            a, ca, ma = decode(h.actor0, h.collider0)
            b, cb, mb = decode(h.actor1, h.collider1)
            for j in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                c = data[j]
                f = abs(sum(c.impulse[k] * c.normal[k] for k in range(3))) * 480
                depth = -1000 * c.separation
                if f < 1e-6 and depth <= 0:
                    continue
                self.contacts.append(
                    (step, a, b, ca, cb, ma or mb, f, depth, tuple(c.position), tuple(c.normal))
                )
                for link, other in ((a, b), (b, a)):
                    if other in BODIES and link in self.robot_links:
                        parts = link.split("_")
                        if parts[0] in ("left", "right") and parts[1] in DIGITS:
                            self.row.loads[int(parts[0] == "right"), DIGITS.index(parts[1])] += (
                                f / 8
                            )

    def step(self):
        label, q = self.plan[len(self.frames)]
        if self.frames:
            q = self.bow_pressure.update(self, q)
            self.plan[len(self.frames)] = (label, q)
        low, high = np.moveaxis(self.robot.bounds, -1, 0)
        require(np.all((q >= low) & (q <= high)), "Joint limit exceeded")
        self.part = 0
        self.row = SimpleNamespace(label=label, loads=np.zeros((2, 5)))
        self.previous = self.robot.target.copy()
        self.robot.step(q.reshape(2, 28), label)
        self.sample()
        self.frames.append(self.row)
        self.peak = np.maximum(self.peak, self.row.loads)
        return label

    def trace(self):
        return {
            "links": np.stack(self.links),
            "names": np.array(self.robot.meta.link_names),
            "poses": np.stack(self.samples),
            "contacts": np.array(self.contacts, dtype=CONTACT),
            "masses": np.array(self.masses_kg),
            "targets": np.stack([q for _, q in self.plan]),
        }

    def run(self, sim, index):
        from .verify_concert_cello import verify

        require(sim is self.robot and index == 0 and not self.frames, "Reset the scene first")
        for _ in self.plan:
            yield self.step()
        self.result = verify(**self.trace())
