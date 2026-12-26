"""Load the cup with the right hand, then meter three pours with the left."""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from .safety import reporting_links, require
from .verify_meter import BODIES, DICE, DIGITS, HZ, MODELS, SUBSTEPS, TASK, verify


def plan(robot):
    """Read only joint-space commands. All object motion comes from the private stage."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / (TASK + "_motion.usdc")))
    root = stage.GetDefaultPrim()
    joints = np.asarray(root.GetAttribute("jointTargetsRad").Get()).reshape(-1, 2, 28)
    labels = root.GetAttribute("phases").Get()
    ticks = root.GetAttribute("ticks").Get()
    low, high = robot.bounds.transpose(2, 0, 1)
    require(np.all((joints >= low) & (joints <= high)), "Joint limit")
    require(np.max(abs(np.diff(joints, axis=0))) * HZ / SUBSTEPS <= 2, "Joint speed")
    require(np.allclose(joints[[0, -1]], robot.home, atol=1e-6), "Home pose")
    return list(
        zip(np.repeat(labels, ticks).tolist(), joints.reshape(-1, 56), strict=True)
    )


@lru_cache(maxsize=1024)
def decode(actor, collider):
    from pxr import PhysicsSchemaTools

    name = PhysicsSchemaTools.intToSdfPath(actor).name
    path = PhysicsSchemaTools.intToSdfPath(collider)
    return (
        "desk" if name == "Table" else name,
        "_DIP_rubber_link/" in str(path),
        path.name,
    )


class MeterDice:
    robot = "tabletop_revotron"
    actions = ("Pour one at a time",)
    target = "Cup + dice"

    def __init__(self, robot):
        from pxr import UsdPhysics, UsdUtils

        from ..physics import STEP

        require(STEP == 1 / HZ and robot.ids.size == 56, "Unexpected physics setup")
        self.robot = robot
        self.robot_links = reporting_links(robot)
        require(len(self.robot_links) == 66, "Incomplete robot reporting")
        physics = UsdUtils.StageCache.Get().Find(robot.sid)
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
            "Unexpected object joint",
        )
        scene = physics.GetPrimAtPath("/Physics")
        require(
            scene.GetAttribute("physxScene:enableEnhancedDeterminism").Get()
            and scene.GetAttribute("physxScene:timeStepsPerSecond").Get() == HZ,
            "Unexpected PhysX scene",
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
            for part in prim.GetChildren():
                require(
                    part.HasAPI(UsdPhysics.CollisionAPI)
                    and abs(
                        part.GetAttribute("physxCollision:contactOffset").Get()
                        - 0.00025
                    )
                    < 1e-9
                    and part.GetAttribute("physxCollision:restOffset").Get() == 0,
                    "Unexpected collision settings",
                )
            self.views.append(body)
            self.objs.append(robot.stage.GetPrimAtPath("/World" + path))
        self.masses_kg = [v.get_masses().item() for v in self.views]
        self.materials = [
            np.unique(v.get_material_properties()[0], axis=0).tolist()
            for v in self.views
        ]
        self.plan = plan(robot)
        self.frames = []
        self.result = None
        self.peak = np.zeros((2, 5))
        self.drive = np.empty((1, 56), np.float32)
        self.instances = np.zeros(1, np.int32)
        self.contacts = []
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
        heads, data = self.robot.sim.get_contact_report()
        for h in heads:
            if not h.num_contact_data:
                continue
            a, pad_a, ca = decode(h.actor0, h.collider0)
            b, pad_b, cb = decode(h.actor1, h.collider1)
            kind = "soft" if pad_a or pad_b else "rigid"
            start = h.contact_data_offset
            for j in range(start, start + h.num_contact_data):
                c = data[j]
                force = abs(sum(c.impulse[k] * c.normal[k] for k in range(3))) * HZ
                depth = -1000 * c.separation
                if force < 1e-6 and depth <= 0:
                    continue
                self.contacts.append(
                    (step, a, b, kind, force, depth, ca, cb, *c.position, *c.normal)
                )
                if a in BODIES or b in BODIES:
                    body, link = (a, b) if a in BODIES else (b, a)
                    side = 1 if body in DICE else 0
                    if (
                        link in self.robot_links
                        and link.partition("_")[2].split("_")[0] in DIGITS
                    ):
                        self.row.loads[side, DIGITS.index(link.split("_")[1])] += (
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
            "plan_ticks": len(self.plan),
            "steps": self.robot.clock,
        }

    def run(self, sim, index):
        require(
            sim is self.robot and index == 0 and not self.frames,
            "Reset the scene first",
        )
        for _ in self.plan:
            yield self.step()
        self.result = verify(**self.trace())
