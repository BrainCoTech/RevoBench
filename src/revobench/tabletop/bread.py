"""Fixed-start fork and spatula skills. Only RevoTron joint targets are written."""

from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .safety import reporting_links, require
from .verify_bread import BODIES, GRAVITY_STEPS, HANDS, RATE, TASK, verify

ORIGIN = np.array([0.0, 0.60, 0.8225])
DIGITS = ("thumb", "index", "middle", "ring", "little")


def plan(robot):
    """Only the 56 robot drives are commanded, with eight substeps per tick."""
    from pxr import Usd

    path = Path(__file__).parents[1] / "models" / (TASK + "_motion.usdc")
    stage = Usd.Stage.Open(str(path))
    joints = stage.GetDefaultPrim().GetAttribute("jointTargetsRad").Get()
    q = np.asarray(joints).reshape(-1, 2, 28)
    low, high = robot.bounds.transpose(2, 0, 1)
    require(np.all((low <= q) & (q <= high)), "Joint limit")
    require(np.max(np.abs(np.diff(q, axis=0))) * 60 <= 2, "Joint speed")
    phases = [
        (GRAVITY_STEPS // 8, "Gravity"),
        (62, "Settle"),
        (245, "Reach"),
        (324, "Grip handles"),
        (382, "Lift both tools"),
        (472, "Carry to plate"),
        (517, "Align blade and fork"),
        (557, "Brace crust"),
        (820, "Lift edge"),
        (895, "Turn on crust"),
        (1002, "Receive and lower"),
        (1138, "Center toast"),
        (1206, "Steady with blade"),
        (1410, "Withdraw fork"),
        (1625, "Return tools"),
        (1679, "Release handles"),
        (1942, "Withdraw"),
        (len(q), "Settle"),
    ]
    return [
        (next(label for end, label in phases if k < end), row.ravel())
        for k, row in enumerate(q)
    ]


@lru_cache(maxsize=256)
def decode(actor, collider):
    from pxr import PhysicsSchemaTools

    name = PhysicsSchemaTools.intToSdfPath(actor).name
    path = str(PhysicsSchemaTools.intToSdfPath(collider))
    return ("desk" if name == "Table" else name), "_DIP_rubber_link/" in path


class TurnBread:
    robot = "tabletop_revotron"
    actions = ("Turn bread",)
    target = "Fork + spatula"

    def __init__(self, robot):
        from pxr import UsdUtils

        self.robot = robot
        self.robot_links = reporting_links(robot)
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

        from ..physics import matrices

        # Use the same full-precision transforms as the MT fingertips.
        for obj, matrix in zip(self.objs, matrices(self.poses), strict=True):
            obj.GetAttribute("xformOp:transform").Set(Gf.Matrix4d(matrix.T.tolist()))

    def before_step(self):
        if self.part:
            self.sample()
        self.part += 1
        # Interpolate the commanded joints at 480 Hz. All four objects remain
        # free bodies. Their measured poses are only used for display and audit.
        q = self.previous + (self.robot.target - self.previous) * (self.part / 8)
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
                if abs(f) < 1e-6 and depth <= 0:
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
                            ] += f / 8
        self.samples.append(
            {
                "step": self.robot.clock,
                "poses": poses.tolist(),
                "elbow_m": elbow,
                "hand_xyzw": links[self.palms, 3:7].tolist(),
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
            "gravity_steps": GRAVITY_STEPS,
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
        return verify(self.trace())

    def run(self, sim, index):
        require(
            sim is self.robot and index == 0 and not self.frames,
            "Reset the scene first",
        )
        for _ in self.plan:
            yield self.step().label
        self.result = self.verify()
