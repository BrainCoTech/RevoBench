"""Bimanual mat spreading. Only the 56 robot joints receive commands."""

from array import array
from functools import lru_cache

import numpy as np

from .safety import reporting_links, require
from .unroll_bamboo_mat_motion import plan
from .verify_unroll_bamboo_mat import (
    BODIES,
    CONTACT_COLUMNS,
    DAMPING,
    FINGERS,
    HZ,
    LIMIT,
    STIFFNESS,
    SUBSTEPS,
)


@lru_cache(maxsize=512)
def decode(actor, collider):
    from pxr import PhysicsSchemaTools

    name = PhysicsSchemaTools.intToSdfPath(actor).name
    path = str(PhysicsSchemaTools.intToSdfPath(collider))
    return "desk" if name == "Table" else name, "_DIP_rubber_link/" in path


def check_stage(stage):
    scene = stage.GetPrimAtPath("/Physics")
    require(
        scene.GetAttribute("physxScene:timeStepsPerSecond").Get() == HZ
        and scene.GetAttribute("physxScene:solverType").Get() == "TGS"
        and scene.GetAttribute("physxScene:enableGPUDynamics").Get() is False,
        "Expected the 480 Hz CPU PhysX TGS scene",
    )
    objects = stage.GetPrimAtPath("/Objects")
    require(tuple(objects.GetChildrenNames()) == BODIES, "Unexpected mat bodies")
    root = objects.GetChild(BODIES[0])
    require(
        root.GetAttribute("physxArticulation:enabledSelfCollisions").Get()
        and root.GetAttribute("physxArticulation:sleepThreshold").Get() == 0,
        "Missing self-contact or sleeping mat",
    )
    for prim in objects.GetChildren():
        shape = prim.GetChild("bamboo")
        require(
            prim.GetAttribute("physics:rigidBodyEnabled").Get()
            and prim.GetAttribute("physics:kinematicEnabled").Get() is False
            and prim.GetAttribute("physxRigidBody:disableGravity").Get() is False
            and prim.GetAttribute("physxRigidBody:sleepThreshold").Get() == 0
            and "PhysxContactReportAPI" in prim.GetAppliedSchemas()
            and prim.GetAttribute("physxContactReport:threshold").Get() == 0
            and prim.GetChildrenNames() == ["bamboo"]
            and shape.GetAttribute("physics:collisionEnabled").Get()
            and shape.GetAttribute("physics:approximation").Get() == "convexHull"
            and np.isclose(shape.GetAttribute("physxCollision:contactOffset").Get(), 0.00025)
            and shape.GetAttribute("physxCollision:restOffset").Get() == 0,
            "Invalid dynamic strip or collider on " + prim.GetName(),
        )


class UnrollBambooMat:
    robot = "tabletop_revotron"
    actions = ("Unroll bamboo mat",)
    target = "Bamboo mat"
    slats = BODIES

    def __init__(self, robot):
        from pxr import UsdUtils

        from ..physics import STEP

        require(STEP == 1 / HZ and robot.ids.size == 56, "Unexpected robot or physics rate")
        self.robot = robot
        self.robot_links = reporting_links(robot)
        require(len(self.robot_links) == 66, "Incomplete whole-arm contact reporting")
        check_stage(UsdUtils.StageCache.Get().Find(robot.sid))
        self.mat = robot.view.create_articulation_view("/Objects/" + BODIES[0])
        self.masses_kg = self.mat.get_masses()[0].tolist()
        self.objects = [robot.stage.GetPrimAtPath("/World/Objects/" + name) for name in BODIES]
        self.poses = self.read()
        self.plan = plan(robot)
        self.frames = []
        self.result = None
        self.peak = np.zeros((2, 5))
        self.drive = np.empty((1, 56), np.float32)
        self.instances = np.zeros(1, np.int32)
        self.names = tuple(robot.meta.link_names)
        actors = (*self.names, *BODIES, "desk")
        self.ids = {name: i for i, name in enumerate(actors)}
        self.samples = []
        self.velocities = []
        self.links = []
        self.angles = []
        self.contacts = array("d")

    def check_chain(self):
        mat = self.mat
        meta = mat.shared_metatype
        require(
            mat.count == 1
            and not meta.fixed_base
            and tuple(meta.link_names) == BODIES
            and tuple(meta.dof_names) == tuple(f"binding_{i:02d}" for i in range(1, len(BODIES)))
            and np.allclose(mat.get_dof_limits()[0], np.deg2rad([-2, LIMIT]))
            and np.allclose(mat.get_dof_stiffnesses(), STIFFNESS)
            and np.allclose(mat.get_dof_dampings(), DAMPING)
            and not mat.get_dof_position_targets().any()
            and not mat.get_dof_velocity_targets().any(),
            "Expected a floating chain with passive cotton bindings",
        )

    def read(self):
        return self.mat.get_link_transforms()[0].copy()

    def show(self):
        from pxr import Gf

        from ..physics import matrices

        for prim, matrix in zip(self.objects, matrices(self.poses), strict=True):
            prim.GetAttribute("xformOp:transform").Set(Gf.Matrix4d(matrix.T.tolist()))

    def before_step(self):
        # The preceding fetch is available here. Consume the eighth one in step().
        if self.part:
            self.sample()
        self.part += 1
        q = self.previous + (self.robot.target - self.previous) * (self.part / SUBSTEPS)
        self.drive[0, self.robot.ids] = q
        self.robot.hand.set_dof_position_targets(self.drive, self.instances)

    def sample(self):
        step = self.robot.clock
        require(step == len(self.samples) + 1, "Non-consecutive PhysX samples")
        self.poses = self.read()
        self.samples.append(self.poses)
        self.velocities.append(self.mat.get_link_velocities()[0].copy())
        self.angles.append(self.mat.get_dof_positions()[0].copy())
        self.links.append(self.robot.hand.get_link_transforms()[0].copy())
        heads, data = self.robot.sim.get_contact_report()
        for h in heads:
            if not h.num_contact_data:
                continue
            a, pad_a = decode(h.actor0, h.collider0)
            b, pad_b = decode(h.actor1, h.collider1)
            soft = pad_a or pad_b
            start = h.contact_data_offset
            for j in range(start, start + h.num_contact_data):
                c = data[j]
                impulse, normal = c.impulse, c.normal
                force = abs(sum(impulse[k] * normal[k] for k in range(3))) * HZ
                depth = -1000 * c.separation
                if force < 1e-6 and depth <= 0:
                    continue
                # The contact normal faces actor 0. Retain the individual points
                # including zero-impulse overlaps, self-contact and table support.
                self.contacts.extend(
                    (
                        step,
                        self.ids[a],
                        self.ids[b],
                        soft,
                        force,
                        max(0, depth),
                        *c.position,
                        normal[1],
                    )
                )
                if soft:
                    finger = FINGERS.get(b if pad_b else a)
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
            "angles": np.stack(self.angles),
            "links": np.stack(self.links),
            "names": self.names,
            "contacts": np.frombuffer(self.contacts, dtype=np.float64).reshape(-1, CONTACT_COLUMNS),
            "masses": self.masses_kg,
            "materials": self.mat.get_material_properties()[0].copy(),
            "phases": self.frames,
            "commands": np.stack([q for _, q in self.plan]),
            "steps": self.robot.clock,
        }

    def run(self, sim, index):
        from .verify_unroll_bamboo_mat import verify

        require(sim is self.robot and index == 0 and not self.frames, "Reset the scene first")
        self.check_chain()
        for _ in self.plan:
            yield self.step()
        self.check_chain()
        self.result = verify(**self.trace())
