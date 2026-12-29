"""A two-hand putt. The club, ball and green are three independent PhysX bodies."""

from functools import lru_cache

import numpy as np

from .putt_golf_ball_motion import plan
from .safety import reporting_links, require
from .verify_putt_golf_ball import BODIES, FINGERS, HZ, SUBSTEPS


@lru_cache(maxsize=512)
def decode(actor, collider):
    from pxr import PhysicsSchemaTools

    name = PhysicsSchemaTools.intToSdfPath(actor).name
    path = PhysicsSchemaTools.intToSdfPath(collider)
    shape = "palm_rubber" if "_palm_rubber_link/" in str(path) else path.name
    return name, shape, "_DIP_rubber_link/" in str(path)


class PuttGolfBall:
    robot = "tabletop_revotron"
    actions = ("Bimanual golf putt",)
    target = "Golf putter"

    def __init__(self, robot):
        from pxr import UsdUtils

        from ..physics import STEP

        self.robot = robot
        self.robot_links = reporting_links(robot)
        # Stock palm and proximal shapes only resist load after 1.7 mm
        # of overlap. Use the physical skin at rest in this session. Keep
        # the native fingertip compliance, offsets and materials intact.
        rest = robot.hand.get_rest_offsets().copy()
        offsets = robot.hand.get_contact_offsets().copy()
        shells = rest < -0.001
        rest[shells] = 0.0
        offsets[shells] = 0.00025
        ids = np.zeros(1, np.int32)
        robot.hand.set_contact_offsets(offsets, ids)
        robot.hand.set_rest_offsets(rest, ids)
        require(
            np.array_equal(robot.hand.get_rest_offsets(), rest)
            and np.array_equal(robot.hand.get_contact_offsets(), offsets),
            "Unexpected palm collision offsets",
        )
        stage = UsdUtils.StageCache.Get().Find(robot.sid)
        scene = stage.GetPrimAtPath("/Physics")
        require(
            STEP == 1 / HZ
            and scene.GetAttribute("physxScene:timeStepsPerSecond").Get() == HZ
            and scene.GetAttribute("physxScene:solverType").Get() == "TGS"
            and scene.GetAttribute("physxScene:enableGPUDynamics").Get() is False
            and robot.ids.size == 56
            and len(self.robot_links) == 66,
            "Incomplete 480 Hz RevoTron setup",
        )
        self.views, self.objs = [], []
        for name in BODIES:
            path = "/Objects/" + name
            view = robot.view.create_rigid_body_view(path)
            body = stage.GetPrimAtPath(path)
            require(
                view.count == 1
                and body.GetAttribute("physics:rigidBodyEnabled").Get()
                and not body.GetAttribute("physics:kinematicEnabled").Get()
                and not body.GetAttribute("physxRigidBody:disableGravity").Get()
                and body.GetAttribute("physxRigidBody:sleepThreshold").Get() == 0
                and "PhysxContactReportAPI" in body.GetAppliedSchemas()
                and body.GetAttribute("physxContactReport:threshold").Get() == 0,
                "Missing dynamic body or contact reports for " + name,
            )
            for shape in body.GetChildren():
                require(
                    shape.GetAttribute("physics:collisionEnabled").Get()
                    and np.isclose(
                        shape.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                    )
                    and shape.GetAttribute("physxCollision:restOffset").Get() == 0,
                    "Incorrect collider on " + name,
                )
            self.views.append(view)
            self.objs.append(robot.stage.GetPrimAtPath("/World" + path))
        self.masses_kg = [v.get_masses().item() for v in self.views]
        self.materials = [v.get_material_properties()[0].tolist() for v in self.views]
        self.plan = plan(robot)
        self.drive = np.empty((1, 56), np.float32)
        self.instances = np.zeros(1, np.int32)
        self.frames = []
        self.peak = np.zeros((2, 5))
        self.result = None
        self.samples, self.velocities, self.links, self.contacts = [], [], [], []
        self.joints = []
        self.poses = self.read()

    def read(self):
        return np.stack([view.get_transforms()[0] for view in self.views])

    def show(self):
        from pxr import Gf

        from ..physics import matrices

        for prim, matrix in zip(self.objs, matrices(self.poses), strict=True):
            prim.GetAttribute("xformOp:transform").Set(Gf.Matrix4d(matrix.T.tolist()))

    def before_step(self):
        if self.part:
            self.sample()
        self.part += 1
        # Interpolate only the robot targets between consecutive 60 Hz commands.
        q = self.previous + (self.robot.target - self.previous) * (self.part / SUBSTEPS)
        self.drive[0, self.robot.ids] = q
        self.robot.hand.set_dof_position_targets(self.drive, self.instances)

    def sample(self):
        step = self.robot.clock
        self.poses = self.read()
        self.samples.append(self.poses)
        self.velocities.append(np.stack([v.get_velocities()[0] for v in self.views]))
        self.links.append(self.robot.hand.get_link_transforms()[0].copy())
        self.joints.append(self.robot.hand.get_dof_positions()[0, self.robot.ids])
        require(step == len(self.samples), "Non-consecutive PhysX samples")
        heads, data = self.robot.sim.get_contact_report()
        for h in heads:
            if not h.num_contact_data:
                continue
            a, ca, pad_a = decode(h.actor0, h.collider0)
            b, cb, pad_b = decode(h.actor1, h.collider1)
            kind = "soft" if pad_a or pad_b else "rigid"
            start = h.contact_data_offset
            for j in range(start, start + h.num_contact_data):
                c = data[j]
                force = abs(sum(c.impulse[k] * c.normal[k] for k in range(3))) * HZ
                # The fixed base mesh reaches z = -1.63e-16 m at the nominal
                # floor. Round only double-precision noise on unloaded pairs.
                depth = -1000 * c.separation
                if force == 0 and abs(c.separation) <= np.finfo(float).eps:
                    depth = 0.0
                if force == 0 and depth <= 0:
                    continue
                self.contacts.append(
                    (step, a, b, kind, force, depth, ca, cb, *c.position, *c.normal)
                )
                if kind == "soft" and "putter" in (a, b):
                    finger = FINGERS.get(b if a == "putter" else a)
                    if finger is not None:
                        self.loads[finger] += force / SUBSTEPS

    def step(self):
        label, q = self.plan[len(self.frames)]
        self.loads = np.zeros_like(self.peak)
        self.previous = self.robot.target.copy()
        self.part = 0
        self.robot.step(q, label)
        self.sample()
        self.peak = np.maximum(self.peak, self.loads)
        self.frames.append(label)
        return label

    def trace(self):
        return {
            "poses": np.stack(self.samples),
            "velocities": np.stack(self.velocities),
            "links": np.stack(self.links),
            "joints": np.stack(self.joints),
            "names": list(self.robot.meta.link_names),
            "contacts": self.contacts,
            "masses": self.masses_kg,
            "materials": self.materials,
            "phases": self.frames,
            "plan_ticks": len(self.plan),
            "steps": self.robot.clock,
        }

    def run(self, sim, index):
        from .verify_putt_golf_ball import verify

        require(sim is self.robot and index == 0 and not self.frames, "Reset the scene first")
        for _ in self.plan:
            yield self.step()
        self.result = verify(**self.trace())
