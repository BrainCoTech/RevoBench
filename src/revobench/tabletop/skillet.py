"""Carry a skillet by its handle and curved heel, with a free lemon."""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from .safety import reporting_links, require
from .skillet_motion import plan
from .verify_skillet import BODIES, DIGITS, HZ, SUBSTEPS, verify


@lru_cache(maxsize=256)
def decode(actor, collider):
    from pxr import PhysicsSchemaTools

    name = PhysicsSchemaTools.intToSdfPath(actor).name
    path = str(PhysicsSchemaTools.intToSdfPath(collider))
    return "desk" if name == "Table" else name, "_DIP_rubber_link/" in path, path.split("/")[-1]


class LoadedSkillet:
    robot = "tabletop_revotron"
    actions = ("Move loaded skillet",)
    target = "Skillet"

    def __init__(self, robot):
        from pxr import UsdPhysics, UsdUtils

        from ..physics import STEP

        require(
            STEP == 1 / HZ and np.array_equal(np.sort(robot.ids.ravel()), np.arange(56)),
            "Unexpected physics setup",
        )
        self.robot = robot
        self.robot_links = reporting_links(robot)
        require(len(self.robot_links) == 66, "Incomplete robot reporting")
        physics = UsdUtils.StageCache.Get().Find(robot.sid)
        scene = physics.GetPrimAtPath("/Physics")
        require(scene.GetAttribute("physxScene:timeStepsPerSecond").Get() == HZ, "Wrong PhysX rate")
        require(
            not any(
                p.IsA(UsdPhysics.Joint)
                and any(
                    t.pathString.startswith("/Objects/")
                    for key in ("body0", "body1")
                    for t in p.GetRelationship("physics:" + key).GetTargets()
                )
                for p in physics.Traverse()
            ),
            "Unexpected skillet scene joint",
        )
        self.views, self.objs = [], []
        require(
            set(physics.GetPrimAtPath("/Objects").GetChildrenNames()) == set(BODIES),
            "Unexpected scene objects",
        )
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
            for shape in prim.GetChildren():
                require(
                    shape.GetAttribute("physics:collisionEnabled").Get()
                    and shape.GetAttribute("physics:approximation").Get() == "convexHull"
                    and np.isclose(
                        shape.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                    )
                    and shape.GetAttribute("physxCollision:restOffset").Get() == 0.0,
                    "Invalid scan collider for " + name,
                )
            self.views.append(body)
            self.objs.append(robot.stage.GetPrimAtPath("/World" + path))
        self.masses_kg = [v.get_masses().item() for v in self.views]
        self.materials = [v.get_material_properties()[0].tolist() for v in self.views]
        self.plan = plan(robot)
        self.frames = []
        self.result = None
        self.peak = np.zeros((2, 5))
        self.drive = np.empty((1, 56), np.float32)
        self.instances = np.zeros(1, np.int32)
        self.contacts = []
        self.friction = []
        self.links = []
        self.samples = []
        self.poses = self.read()

    def read(self):
        return np.stack([body.get_transforms()[0] for body in self.views])

    def show(self):
        from pxr import Gf

        from ..physics import matrices

        # Match the link display's double-precision transforms, including near zero yaw.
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
        """One record per fetch_results, including the last substep of every tick."""
        self.poses = self.read()
        self.samples.append(self.poses)
        self.links.append(self.robot.hand.get_link_transforms()[0].copy())
        step = self.robot.clock
        require(step == len(self.samples), "Non-consecutive PhysX samples")
        heads, data, anchors = self.robot.sim.get_full_contact_report()
        for h in heads:
            if not h.num_contact_data:
                continue
            a, pad_a, part_a = decode(h.actor0, h.collider0)
            b, pad_b, part_b = decode(h.actor1, h.collider1)
            kind = "soft" if pad_a or pad_b else "rigid"
            if "skillet" in (a, b) and (a in self.robot_links or b in self.robot_links):
                start = h.friction_anchors_offset
                for j in range(start, start + h.num_friction_anchors_data):
                    c = anchors[j]
                    self.friction.append(
                        (step, a, b, kind, *c.position, *c.impulse, part_a, part_b)
                    )
            start = h.contact_data_offset
            for j in range(start, start + h.num_contact_data):
                c = data[j]
                impulse, normal = c.impulse, c.normal
                force = abs(sum(impulse[k] * normal[k] for k in range(3))) * HZ
                depth = -1000 * c.separation
                if force < 1e-6 and depth <= 0:
                    continue
                self.contacts.append(
                    (step, a, b, kind, force, depth, *c.position, *normal, part_a, part_b)
                )
                if "skillet" in (a, b):
                    link = b if a in BODIES else a
                    if link.startswith(("left_", "right_")) and link.split("_")[1] in DIGITS:
                        hand = int(link.startswith("right_"))
                        self.row.loads[hand, DIGITS.index(link.split("_")[1])] += force / SUBSTEPS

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
            "friction": self.friction,
            "masses": self.masses_kg,
            "materials": self.materials,
            "plan_ticks": len(self.plan),
            "steps": self.robot.clock,
        }

    def run(self, sim, index):
        require(sim is self.robot and index == 0 and not self.frames, "Reset the scene first")
        for _ in self.plan:
            yield self.step()
        self.result = verify(**self.trace())
