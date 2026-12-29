"""Two hands on one free rolling pin. Only the robot receives joint targets."""

from functools import lru_cache

import numpy as np

from .safety import reporting_links, require
from .verify_roller_sponge import (
    BODIES,
    DAMPING,
    FINGERS,
    HEIGHT,
    HZ,
    SCOUR,
    SKIN,
    STIFFNESS,
    STRIPS,
    STROKE,
    SUBSTEPS,
    crown_error,
    crown_rows,
    foam_fraction,
    strip_profile,
    verify,
)


@lru_cache(maxsize=256)
def decode(actor, collider):
    from pxr import PhysicsSchemaTools

    name = PhysicsSchemaTools.intToSdfPath(actor).name
    path = PhysicsSchemaTools.intToSdfPath(collider)
    return "desk" if name == "Table" else name, path.name, "_DIP_rubber_link/" in str(path)


class SpongeSkin:
    """Deform the original surface in the free backing's local coordinates."""

    def __init__(self, prim):
        self.points = prim.GetAttribute("points")
        self.normals = prim.GetAttribute("normals")
        self.rest = np.asarray(self.points.Get())
        self.normal = np.asarray(self.normals.Get())
        self.rows = crown_rows(self.rest)
        self.y, self.index = np.unique(self.rest[:, 1] * 1000, return_inverse=True)
        self.fraction = foam_fraction(self.rest[:, 2])

    def update(self, travel):
        from pxr import Vt

        profile = strip_profile(travel)
        displacement = profile(self.y)[self.index]
        points = self.rest.copy()
        points[:, 2] -= self.fraction * displacement / 1000
        crown_error(points[self.rows, 2], travel[:, None])

        # Inverse transpose of the vertical compression's Jacobian, up to
        # normalization. The slope term tilts the normals along the trough.
        normals = self.normal.copy()
        scale = np.where(self.fraction > 0, 1 - displacement / (HEIGHT - SCOUR), 1)
        normals[:, :2] *= scale[:, None]
        normals[:, 1] += normals[:, 2] * self.fraction * profile(self.y, 1)[self.index]
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        self.points.Set(Vt.Vec3fArray.FromNumpy(points))
        self.normals.Set(Vt.Vec3fArray.FromNumpy(normals))


class RollerSponge:
    robot = "tabletop_revotron"
    actions = ("Roll over sponge",)
    target = "Rolling pin"

    def __init__(self, robot):
        from pxr import UsdUtils

        from ..physics import STEP
        from .roller_sponge_motion import plan

        require(STEP == 1 / HZ and robot.ids.size == 56, "Unexpected physics setup")
        self.robot = robot
        self.robot_links = reporting_links(robot)
        require(len(self.robot_links) == 66, "Incomplete robot reporting")
        physics = UsdUtils.StageCache.Get().Find(robot.sid)
        scene = physics.GetPrimAtPath("/Physics")
        require(
            scene.GetAttribute("physxScene:timeStepsPerSecond").Get() == HZ
            and scene.GetAttribute("physxScene:solverType").Get() == "TGS"
            and not scene.GetAttribute("physxScene:enableGPUDynamics").Get(),
            "Expected 480 Hz CPU PhysX TGS",
        )
        hand_friction = robot.hand.get_material_properties()[..., :2]
        require((hand_friction <= 1.0).all(), "Excessive hand friction")
        self.pin = robot.view.create_rigid_body_view("/Objects/pin")
        self.foam = robot.view.create_articulation_view("/Objects/sponge")
        links = list(self.foam.shared_metatype.link_names)
        require(
            self.pin.count == self.foam.count == 1
            and not self.foam.shared_metatype.fixed_base
            and set(links) == set(BODIES[1:])
            and self.foam.max_dofs == len(STRIPS),
            "Missing pin or foam strips",
        )
        require(
            np.allclose(self.foam.get_dof_limits(), [-STROKE / 1000, 0])
            and np.allclose(self.foam.get_dof_stiffnesses(), STIFFNESS)
            and np.allclose(self.foam.get_dof_dampings(), DAMPING)
            and not self.foam.get_dof_position_targets().any()
            and not self.foam.get_dof_velocity_targets().any(),
            "Foam springs must be passive",
        )
        self.order = [links.index(n) for n in BODIES[1:]]
        self.objs = []
        for name in BODIES:
            path = "/Objects/" + name
            prim = physics.GetPrimAtPath(path)
            require(
                prim.GetAttribute("physics:rigidBodyEnabled").Get()
                and not prim.GetAttribute("physics:kinematicEnabled").Get()
                and not prim.GetAttribute("physxRigidBody:disableGravity").Get()
                and prim.GetAttribute("physxRigidBody:sleepThreshold").Get() == 0
                and "PhysxContactReportAPI" in prim.GetAppliedSchemas()
                and prim.GetAttribute("physxContactReport:threshold").Get() == 0,
                "Missing dynamic body or reports for " + name,
            )
            for shape in prim.GetChildren():
                require(
                    np.isclose(
                        shape.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                    )
                    and shape.GetAttribute("physxCollision:restOffset").Get() == 0,
                    "Incorrect collision offsets for " + name,
                )
            self.objs.append(robot.stage.GetPrimAtPath("/World" + path))
        self.skin = SpongeSkin(robot.stage.GetPrimAtPath(SKIN))
        self.masses_kg = [
            self.pin.get_masses().item(),
            *self.foam.get_masses()[0, self.order].tolist(),
        ]
        self.materials = [
            self.pin.get_material_properties()[0].tolist(),
            self.foam.get_material_properties()[0].tolist(),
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
        self.velocities = []
        self.joints = []
        self.poses = self.read()

    def read(self):
        return np.concatenate(
            (self.pin.get_transforms(), self.foam.get_link_transforms()[0, self.order])
        )

    def show(self):
        from pxr import Gf, Sdf, Usd

        from ..physics import matrices

        world = matrices(self.poses)
        # Project the measured relative translations onto the backing's Z.
        # Its rigid motion carries both the scouring layer and the foam.
        travel = (world[1, :3, 3] - world[2:, :3, 3]) @ world[1, :3, 2] * 1000
        with Usd.EditContext(self.robot.stage, self.robot.edits), Sdf.ChangeBlock():
            for prim, matrix in zip(self.objs, world, strict=True):
                prim.GetAttribute("xformOp:transform").Set(Gf.Matrix4d(matrix.T.tolist()))
            self.skin.update(travel)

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
        self.velocities.append(
            np.concatenate(
                (self.pin.get_velocities(), self.foam.get_link_velocities()[0, self.order])
            )
        )
        self.links.append(self.robot.hand.get_link_transforms()[0].copy())
        self.joints.append(self.robot.hand.get_dof_positions().take(self.robot.ids))
        step = self.robot.clock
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
                depth = -1000 * c.separation
                if force < 1e-6 and depth <= 0:
                    continue
                section = ca if a == "pin" else cb if b == "pin" else ""
                self.contacts.append((step, a, b, kind, force, depth, section, *c.position))
                if kind == "soft" and "pin" in (a, b):
                    finger = FINGERS.get(b if a == "pin" else a)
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
            "q": np.stack(self.joints),
            "names": list(self.robot.meta.link_names),
            "contacts": self.contacts,
            "masses": self.masses_kg,
            "materials": self.materials,
            "phases": self.frames,
            "plan_ticks": len(self.plan),
            "steps": self.robot.clock,
        }

    def run(self, sim, index):
        require(sim is self.robot and index == 0 and not self.frames, "Reset the scene first")
        for _ in self.plan:
            yield self.step()
        self.result = verify(**self.trace())
