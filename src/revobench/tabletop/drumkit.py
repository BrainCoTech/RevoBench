"""Rock groove on six independent PhysX bodies. Only the robot gets commands."""

from functools import lru_cache

import numpy as np

from .drumkit_motion import BODIES, DIGITS, HZ, OPEN, SIDES, START, SUBSTEPS, adjust, plan
from .safety import reporting_links, require

TIP_CHANNELS = {
    f"{side}_{digit}_DIP_Link": (i, j)
    for i, side in enumerate(SIDES)
    for j, digit in enumerate(DIGITS)
}


@lru_cache(maxsize=512)
def decode(actor, collider):
    from pxr import PhysicsSchemaTools

    link = PhysicsSchemaTools.intToSdfPath(actor).name
    shape = PhysicsSchemaTools.intToSdfPath(collider)
    return (
        link,
        shape.pathString.split("/collisions/")[-1].split("/")[0]
        if "/collisions/" in str(shape)
        else shape.name,
        "_DIP_rubber_link/" in str(shape),
    )


class Drumkit:
    robot = "tabletop_revotron"
    actions = ("Rock Groove",)
    target = "Left + right drumsticks"

    def __init__(self, robot):
        from pxr import UsdUtils

        from ..physics import STEP

        require(STEP == 1 / HZ and robot.ids.size == 56, "Wrong physics rate or robot")
        self.robot = robot
        self.names = list(robot.meta.link_names)
        require(len(reporting_links(robot)) == 66, "Incomplete reporting")
        stage = UsdUtils.StageCache.Get().Find(robot.sid)
        from .verify_drumkit import verify_rig

        verify_rig(stage)
        scene = stage.GetPrimAtPath("/Physics")
        require(
            scene.GetAttribute("physxScene:solverType").Get() == "TGS"
            and not scene.GetAttribute("physxScene:enableGPUDynamics").Get()
            and scene.GetAttribute("physxScene:timeStepsPerSecond").Get() == HZ,
            "Expected CPU TGS",
        )
        self.objs = [robot.stage.GetPrimAtPath("/World/Objects/" + b) for b in BODIES]
        self.bodies = [robot.view.create_rigid_body_view("/" + b) for b in BODIES]
        require(all(b.count == 1 for b in self.bodies), "Missing body")
        self.masses_kg = [float(b.get_masses().item()) for b in self.bodies]
        self.plan = plan()
        self.palms = [self.names.index(s + "_hand_base_link") for s in SIDES]
        self.correction = np.zeros(2)
        self.start = np.column_stack((START, OPEN))
        lo, hi = robot.bounds.transpose(2, 0, 1)
        self.lo, self.hi = lo, hi
        require(np.all((self.start >= lo) & (self.start <= hi)), "Reset limits")
        self.instance = np.zeros(1, np.int32)
        self.drive = np.empty((1, 56), np.float32)
        self.drive[0, robot.ids] = self.start
        # The public palm and proximal links normally rest 1.7 mm inside
        # their colliders. Enforce the kit's zero-rest convention on this
        # simulation instance while retaining the original rubber material.
        rest = robot.hand.get_rest_offsets()
        robot.hand.set_rest_offsets(np.zeros_like(rest), self.instance)
        contact = robot.hand.get_contact_offsets()
        robot.hand.set_contact_offsets(np.full_like(contact, 0.00025), self.instance)
        require(
            np.all(robot.hand.get_rest_offsets() == 0)
            and np.allclose(robot.hand.get_contact_offsets(), 0.00025),
            "Incorrect robot contact offsets",
        )
        # One reset of the articulation to the authored matched grip. The sticks
        # have already been integrated under gravity by Physics.__init__.
        robot.hand.set_dof_positions(self.drive, self.instance)
        robot.hand.set_dof_position_targets(self.drive, self.instance)
        self.poses = self.read()
        self.frames = []
        self.peak = np.zeros((2, 5))
        self.links = []
        self.samples = []
        self.contacts = []
        self.reports = []
        self.tick = 0
        self.result = None

    def read(self):
        return np.stack([b.get_transforms()[0] for b in self.bodies])

    def show(self):
        from pxr import Gf

        from ..physics import matrices

        for obj, matrix in zip(self.objs, matrices(self.poses), strict=True):
            obj.GetAttribute("xformOp:transform").Set(Gf.Matrix4d(matrix.T.tolist()))

    def before_step(self):
        if self.part:
            self.sample()
        self.part += 1
        prev = self.plan[self.tick - 1] if self.tick else self.start
        # Apply the initial grasp target immediately. Interpolate the subsequent
        # 60 Hz setpoints across the native solver steps.
        self.drive[0, self.robot.ids] = prev + (self.plan[self.tick] - prev) * (
            1.0 if self.tick == 0 else self.part / SUBSTEPS
        )
        self.robot.hand.set_dof_position_targets(self.drive, self.instance)

    def sample(self):
        step = len(self.samples)
        self.poses = self.read()
        self.samples.append(self.poses)
        self.links.append(self.robot.hand.get_link_transforms()[0].copy())
        heads, data = self.robot.sim.get_contact_report()
        start = len(self.contacts)
        for h in heads:
            if not h.num_contact_data:
                continue
            a, ca, sa = decode(h.actor0, h.collider0)
            b, cb, sb = decode(h.actor1, h.collider1)
            tip = TIP_CHANNELS.get(a if sa else b) if sa or sb else None
            for k in range(
                h.contact_data_offset, h.contact_data_offset + h.num_contact_data
            ):
                c = data[k]
                impulse = abs(sum(x * y for x, y in zip(c.normal, c.impulse)))
                if impulse > 0 or c.separation < 0:
                    if tip is not None:
                        self.loads[tip] += impulse * HZ / SUBSTEPS
                    self.contacts.append(
                        (
                            step,
                            a,
                            b,
                            ca,
                            cb,
                            "soft" if sa or sb else "rigid",
                            impulse,
                            -1000 * c.separation,
                            *c.position,
                            *c.normal,
                        )
                    )

        self.reports.append(len(self.contacts) - start)

    def evidence(self):
        from .verify_drumkit import pack

        trace = {
            "poses": np.array(self.samples),
            "links": np.array(self.links),
            "names": self.names,
            "bodies": BODIES,
            "targets": self.plan,
        }
        physics = dict(reports=self.reports, **pack(self.contacts))
        return trace, physics

    def verify(self):
        from .verify_drumkit import check

        self.metrics, self.impacts = check(*self.evidence())
        return self.metrics

    def step(self):
        if self.tick:
            self.plan[self.tick] = adjust(
                self.plan[self.tick],
                self.links[-1][self.palms],
                self.poses[:2],
                self.correction,
                self.tick,
            )
        require(
            np.all(
                (self.plan[self.tick] >= self.lo) & (self.plan[self.tick] <= self.hi)
            ),
            "Drive limit",
        )
        self.part = 0
        self.loads = np.zeros_like(self.peak)
        label = self.robot.step(self.plan[self.tick], "Rock Groove")
        self.sample()
        self.peak = np.maximum(self.peak, self.loads)
        self.frames.append(label)
        self.tick += 1
        return label

    def run(self, sim, index):
        require(
            self.robot is sim and not self.tick and index == 0, "Reset the scene first"
        )
        for _ in self.plan:
            yield self.step()
        self.result = self.verify()
