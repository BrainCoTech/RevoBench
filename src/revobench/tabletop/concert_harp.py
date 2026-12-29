"""Play the harp through RevoTron joint drives and sample each PhysX step."""

from functools import lru_cache

import numpy as np

from .concert_harp_model import FINGERS, HZ, SIDES, STRINGS, SUBSTEPS
from .safety import reporting_links, require

TIP_CHANNELS = {
    f"{side}_{digit}_DIP_Link": (i, j)
    for i, side in enumerate(SIDES)
    for j, digit in enumerate((*FINGERS, "little"))
}


@lru_cache(maxsize=512)
def identify(actor, collider):
    from pxr import PhysicsSchemaTools

    name = PhysicsSchemaTools.intToSdfPath(actor).name
    path = str(PhysicsSchemaTools.intToSdfPath(collider))
    return name, "_DIP_rubber_link/" in path


class ConcertHarp:
    robot = "tabletop_revotron"
    actions = ("Play Canon in D",)
    target = "Concert harp"

    def __init__(self, robot):
        from pxr import UsdUtils

        from ..physics import STEP
        from .concert_harp_motion import plan

        self.robot = robot
        self.names = list(robot.meta.link_names)
        require(len(reporting_links(robot)) == 66 and robot.ids.size == 56, "Unexpected robot")
        stage = UsdUtils.StageCache.Get().Find(robot.sid)
        scene = stage.GetPrimAtPath("/Physics")
        require(
            STEP == 1 / HZ
            and scene.GetAttribute("physxScene:solverType").Get() == "TGS"
            and scene.GetAttribute("physxScene:timeStepsPerSecond").Get() == HZ
            and scene.GetAttribute("physxScene:enableGPUDynamics").Get() is False,
            "Expected 480 Hz CPU TGS",
        )
        self.bodies = robot.view.create_rigid_body_view("/Objects/string_*")
        paths = list(self.bodies.prim_paths)
        self.order = [paths.index("/Objects/" + n) for n in STRINGS]
        self.masses_kg = [float(m) for m in self.bodies.get_masses().ravel()]
        self.peak = np.zeros((2, 5))
        self.visuals = []
        for name in STRINGS:
            path = "/Objects/" + name
            p = stage.GetPrimAtPath(path)
            require(
                p.GetAttribute("physics:rigidBodyEnabled").Get() is True
                and p.GetAttribute("physics:kinematicEnabled").Get() is False
                and p.GetAttribute("physxRigidBody:disableGravity").Get() is False
                and p.GetAttribute("physxRigidBody:sleepThreshold").Get() == 0
                and p.GetAttribute("physxContactReport:threshold").Get() == 0,
                "Invalid span " + name,
            )
            self.visuals.append(
                robot.stage.GetPrimAtPath("/World" + path).GetAttribute("xformOp:transform")
            )
        self.plan = plan(robot)
        self.drive = np.empty((1, 56), np.float32)
        self.instances = np.zeros(1, np.int32)
        self.samples, self.velocities, self.links, self.contacts = [], [], [], []
        self.result = None

    def before_step(self):
        if self.part:
            self.sample()
        self.part += 1
        # Interpolate only the two adjacent 60 Hz commands across the solver steps.
        self.drive[0, self.robot.ids] = self.previous + (self.robot.target - self.previous) * (
            self.part / SUBSTEPS
        )
        self.robot.hand.set_dof_position_targets(self.drive, self.instances)

    def sample(self):
        tick = self.robot.clock
        require(tick == len(self.samples) + 1, "Missing substep")
        self.samples.append(self.bodies.get_transforms()[self.order])
        self.velocities.append(self.bodies.get_velocities()[self.order])
        self.links.append(self.robot.hand.get_link_transforms()[0].copy())
        headers, points = self.robot.sim.get_contact_report()
        for h in headers:
            if not h.num_contact_data:
                continue
            a, soft_a = identify(h.actor0, h.collider0)
            b, soft_b = identify(h.actor1, h.collider1)
            kind = "soft" if soft_a or soft_b else "rigid"
            tip = TIP_CHANNELS.get(a if soft_a else b) if kind == "soft" else None
            start = h.contact_data_offset
            for j in range(start, start + h.num_contact_data):
                c = points[j]
                force = abs(sum(c.impulse[k] * c.normal[k] for k in range(3))) * HZ
                depth = -1000 * c.separation
                if force >= 1e-6 or depth > 0:
                    self.contacts.append((tick, a, b, kind, force, depth, *c.position))
                    if tip is not None:
                        self.loads[tip] += force / SUBSTEPS

    def show(self):
        from pxr import Gf

        from ..physics import matrices

        poses = self.samples[-1] if self.samples else self.bodies.get_transforms()[self.order]
        for attr, m in zip(self.visuals, matrices(poses), strict=True):
            attr.Set(Gf.Matrix4d(m.T.tolist()))

    @property
    def frames(self):
        """Measured string poses at the Viewer's 60 Hz control boundaries."""
        return self.samples[SUBSTEPS - 1 :: SUBSTEPS]

    def trace(self):
        return dict(
            links=np.stack(self.links),
            names=self.names,
            poses=np.stack(self.samples),
            velocities=np.stack(self.velocities),
            contacts=self.contacts,
        )

    def step(self):
        from .concert_harp_motion import BEAT, FIRST

        tick = len(self.samples) // SUBSTEPS
        label = (
            "Ready"
            if tick < FIRST - 12
            else ("Finish" if tick > FIRST + 16 * BEAT + 6 else "Canon in D")
        )
        self.part = 0
        self.loads = np.zeros_like(self.peak)
        self.previous = self.robot.target.copy()
        self.robot.step(self.plan[tick], label)
        self.sample()
        self.peak = np.maximum(self.peak, self.loads)
        return label

    def run(self, sim, index):
        from .verify_concert_harp import verify

        require(sim is self.robot and index == 0 and not self.samples, "Reset the scene first")
        for _ in self.plan:
            yield self.step()
        self.result = verify(**self.trace())
