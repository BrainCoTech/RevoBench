"""Carry a scanned apple with freely grasped utensils using the RevoTron drives."""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from .safety import reporting_links, require
from .verify_apple import (
    BODIES,
    DIGITS,
    MODELS,
    ORIGIN,
    RATE,
    SIDES,
    SUBSTEPS,
    TASK,
    TOOLS,
)

HANDS = dict(zip(TOOLS, SIDES, strict=True))


PHASES = (
    (30, "Gravity"),
    (62, "Settle"),
    (245, "Reach"),
    (324, "Grip handles"),
    (364, "Lift tools"),
    (424, "Angle spoon and blade"),
    (509, "Scoop"),
    (591, "Lift apple"),
    (716, "Carry to plate"),
    (800, "Lower"),
    (873, "Ease tools apart"),
    (921, "Clear rim"),
    (1036, "Return tools"),
    (1090, "Park"),
    (1150, "Release"),
    (1352, "Withdraw"),
    (1536, "Settle"),
)


def plan(robot):
    """Fixed-start IK solution. The motion layer stores only the 56 drive references."""
    from pxr import Usd

    layer = Usd.Stage.Open(str(MODELS / (TASK + "_motion.usdc")))
    targets = layer.GetDefaultPrim().GetAttribute("jointTargetsRad").Get()
    q = np.asarray(targets).reshape(-1, 2, 28)
    low, high = robot.bounds.transpose(2, 0, 1)
    require(
        len(q) == PHASES[-1][0] and np.all((q >= low) & (q <= high)), "Invalid motion"
    )
    require(np.allclose(q[[0, -1]], robot.home, atol=1e-6), "Unexpected robot home")
    require(np.max(np.abs(np.diff(q, axis=0))) * RATE / SUBSTEPS <= 2, "Joint speed")
    return [
        (next(label for end, label in PHASES if k < end), row.ravel())
        for k, row in enumerate(q)
    ]


@lru_cache(maxsize=256)
def decode(actor, collider):
    from pxr import PhysicsSchemaTools

    name = PhysicsSchemaTools.intToSdfPath(actor).name
    path = str(PhysicsSchemaTools.intToSdfPath(collider))
    return ("desk" if name == "Table" else name), "_DIP_rubber_link/" in path


class TransferApple:
    robot = "tabletop_revotron"
    actions = ("Transfer apple",)
    target = "Spoon + spatula"

    def __init__(self, robot):
        from pxr import UsdUtils

        require(robot.ids.size == 56, "Expected 56 robot drives")
        self.robot = robot
        self.robot_links = reporting_links(robot)
        require(len(self.robot_links) == 66, "Incomplete robot reporting")
        self.palms = [
            robot.meta.link_names.index(s + "_hand_base_link") for s in HANDS.values()
        ]
        self.elbows = [robot.meta.link_names.index("Link4_" + s) for s in "LR"]
        self.bodies = [
            robot.view.create_rigid_body_view("/Objects/" + n) for n in BODIES
        ]
        self.objs = [robot.stage.GetPrimAtPath("/World/Objects/" + n) for n in BODIES]
        physics = UsdUtils.StageCache.Get().Find(robot.sid)
        self.masses_kg = {}
        self.com_m = {}
        self.materials = {}
        for key, body in zip(BODIES, self.bodies, strict=True):
            prim = physics.GetPrimAtPath("/Objects/" + key)
            require(
                body.count == 1
                and prim.GetAttribute("physics:rigidBodyEnabled").Get()
                and not prim.GetAttribute("physics:kinematicEnabled").Get()
                and not prim.GetAttribute("physxRigidBody:disableGravity").Get()
                and prim.GetAttribute("physxRigidBody:sleepThreshold").Get() == 0
                and "PhysxContactReportAPI" in prim.GetAppliedSchemas()
                and prim.GetAttribute("physxContactReport:threshold").Get() == 0,
                "Missing free body or contact reports for " + key,
            )
            self.masses_kg[key] = body.get_masses().item()
            self.com_m[key] = body.get_coms()[0, :3].tolist()
            self.materials[key] = np.unique(
                body.get_material_properties()[0], axis=0
            ).tolist()
        self.plan = plan(robot)
        self.result = None
        self.frames = []
        self.samples = []
        self.peak = np.zeros((2, 5))
        self.drive = np.empty((1, 56), np.float32)
        self.instances = np.array([0], np.int32)
        self.read()

    def read(self):
        self.poses = np.stack([body.get_transforms()[0] for body in self.bodies])

    def show(self):
        from pxr import Gf

        # Keep small near-level rotations when USD reconstructs the display
        # matrices used by MT. PhysX returns single-precision quaternions.
        for obj, pose in zip(self.objs, self.poses, strict=True):
            x, y, z, i, j, k, w = pose.tolist()
            obj.GetAttribute("xformOp:translate").Set(Gf.Vec3d(x, y, z))
            obj.GetAttribute("xformOp:orient").Set(Gf.Quatd(w, i, j, k).GetNormalized())

    def before_step(self):
        if self.part:
            self.sample()
        self.part += 1
        # Interpolate the commanded joints at 480 Hz. All four objects remain
        # free bodies. Their measured poses are only used for display and audit.
        q = self.previous + (self.robot.target - self.previous) * (self.part / SUBSTEPS)
        self.drive[0, self.robot.ids] = q
        self.robot.hand.set_dof_position_targets(self.drive, self.instances)

    def sample(self):
        from ..physics import STEP

        require(STEP == 1 / RATE, "Unexpected physics rate")
        self.read()
        poses = self.poses.astype(float)
        poses[:, :3] = (poses[:, :3] - ORIGIN) * 1000
        links = self.robot.hand.get_link_transforms()[0]
        elbow = float(links[self.elbows, 2].max())
        require(np.isfinite(poses).all() and np.isfinite(elbow), "Invalid pose")
        heads, data = self.robot.sim.get_contact_report()
        reports = []
        for h in heads:
            if not h.num_contact_data:
                continue
            a, pa = decode(h.actor0, h.collider0)
            b, pb = decode(h.actor1, h.collider1)
            kind = "soft" if pa or pb else "rigid"
            for j in range(
                h.contact_data_offset, h.contact_data_offset + h.num_contact_data
            ):
                c = data[j]
                n = c.normal
                f = sum(c.impulse[k] * n[k] for k in range(3)) / STEP
                depth = -1000 * c.separation
                require(np.isfinite(f) and np.isfinite(depth), "Invalid contact")
                if f == 0 and depth <= 0:
                    continue
                reports.append(
                    (
                        a,
                        b,
                        kind,
                        f,
                        depth,
                        *((np.array(c.position) - ORIGIN) * 1000),
                        *n,
                    )
                )
                for tool, link in ((a, b), (b, a)):
                    if tool in HANDS and link.startswith(HANDS[tool] + "_"):
                        digit = link.split("_")[1]
                        if digit in DIGITS:
                            self.row.loads[
                                int(tool == "spatula"), DIGITS.index(digit)
                            ] += f / SUBSTEPS
        self.samples.append(
            {
                "step": self.robot.clock,
                "poses": poses.tolist(),
                "elbow_m": elbow,
                "hand_xyzw": links[self.palms, 3:7].tolist(),
                "palms_m": links[self.palms, :3].tolist(),
                "contacts": reports,
            }
        )

    def step(self):
        label, q = self.plan[len(self.frames)]
        self.row = SimpleNamespace(label=label, loads=np.zeros((2, 5)))
        self.previous = self.robot.target.copy()
        self.part = 0
        self.robot.step(q.reshape(2, 28), label)
        self.sample()  # eighth fetch_results, after the last before_step
        self.frames.append(self.row)
        self.peak = np.maximum(self.peak, self.row.loads)
        return self.row

    def trace(self):
        return {
            "task": TASK,
            "rate_hz": RATE,
            "steps": self.robot.clock,
            "ticks": len(self.frames),
            "plan_ticks": len(self.plan),
            "robot_links": sorted(self.robot_links),
            "masses_kg": self.masses_kg,
            "com_m": self.com_m,
            "material_properties": self.materials,
            "body_order": BODIES,
            "origin_m": ORIGIN.tolist(),
            "pose_units": "mm relative to origin, xyzw",
            "hand_frames": ["left_hand_base_link", "right_hand_base_link"],
            "contact_fields": "actor0 actor1 kind N depth_mm x_mm y_mm z_mm nx ny nz",
            "frames": [
                {"label": row.label, "loads_N": row.loads.tolist()}
                for row in self.frames
            ],
            "samples": self.samples,
        }

    def verify(self):
        from .verify_apple import verify

        return verify(self.trace())

    def run(self, sim, index):
        require(
            sim is self.robot and index == 0 and not self.frames,
            "Reset the scene first",
        )
        for _ in self.plan:
            yield self.step().label
        self.result = self.verify()
