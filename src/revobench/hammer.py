"""Pick up the YCB hammer and seat a nail with the right hand."""

from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from .hammer_checks import LOAD, RATE, face_contact, strikes
from .tabletop.safety import (
    reporting_links,
    require,
    verify_hand_posture,
    verify_motion,
)

# Fitted centre, outward normal and butt-to-head axis of the scaled YCB scan.
FACE = np.array([-0.02539613, 0.15794383, 0.0178962])
NORMAL = np.array([0.93123037, 0.36390394, -0.01959527])
AXIS = np.array([-0.36397382, 0.93140918, 0])
DIGITS = ("thumb", "index", "middle", "ring", "little")

GRASP = np.array(
    [
        1.50016,
        1.16174,
        0.19588,
        0.49941,
        0.84276,
        0.04439,
        1.06466,
        0.28107,
        0.49485,
        0.01416,
        1.18152,
        0.33777,
        0.37689,
        -0.01151,
        1.1459,
        0.30775,
        0.37375,
        -0.038,
        1.00174,
        0.22499,
        0.53282,
    ]
)


@lru_cache(maxsize=512)
def path(key):
    from pxr import PhysicsSchemaTools

    return str(PhysicsSchemaTools.intToSdfPath(key))


class Hammer:
    robot = "tabletop_revotron"
    actions = ("Pick Up Hammer", "Drive Nail")
    target = "hammer_pair_hammer"

    def __init__(self, sim):
        from .physics import STEP

        self.dt = STEP
        self.sim = sim
        self.links = reporting_links(sim)
        self.elbows = [sim.meta.link_names.index("Link4_" + side) for side in "LR"]
        self.palm = sim.meta.link_names.index("right_hand_base_link")
        self.tool = sim.view.create_rigid_body_view("/hammer")
        self.board = sim.view.create_articulation_view("/nail_board/board")
        self.obj = sim.stage.GetPrimAtPath("/World/Objects/" + self.target)
        base = "/World/Objects/hammer_pair_nail_board/Model/"
        self.parts = [
            sim.stage.GetPrimAtPath(base + name)
            for name in self.board.shared_metatype.link_names
        ]
        self.nail_id = self.board.shared_metatype.link_names.index("nail")
        sim.set_hand_friction(0.95, 0.85)
        self.max_elbow = 0
        self.depths = {}
        self.part = 0
        self.samples = []
        self.held = None
        self.result = None
        self.wrist_steps = np.zeros(2, dtype=int)
        self.wrist_margin = np.full(2, np.inf)
        self.finger_margin = np.inf
        require(
            len(self.links) == 66 and STEP == 1 / RATE, "Incomplete solver reporting"
        )
        self.read()

    def read(self):
        self.pose = self.tool.get_transforms()[0].copy()
        self.work = self.board.get_link_transforms()[0].copy()
        self.depth = -float(self.board.get_dof_positions()[0, 0])
        self.rot = Rotation.from_quat(self.pose[3:])
        self.face = self.pose[:3] + self.rot.apply(FACE)
        self.normal = self.rot.apply(NORMAL)
        nail = self.work[self.nail_id]
        self.top = nail[:3] + Rotation.from_quat(nail[3:]).apply([0, 0, 0.094])

    def show(self):
        from .physics import show_pose

        show_pose(self.obj, self.pose)
        for prim, pose in zip(self.parts, self.work, strict=True):
            show_pose(prim, pose)

    def sample(self):
        # Contact points refer to the surfaces at the beginning of this step.
        face, normal, top = self.face, self.normal, self.top
        on_face = True
        self.read()
        poses = self.sim.hand.get_link_transforms()[0]
        self.max_elbow = max(self.max_elbow, float(poses[self.elbows, 2].max()))
        self.loads = np.zeros(5)
        q = self.sim.hand.get_dof_positions()[0, self.sim.ids]
        low, high = self.sim.bounds.transpose(2, 0, 1)
        margin = np.minimum(q - low, high - q)
        self.finger_margin = min(self.finger_margin, float(margin[:, 7:].min()))
        self.wrist_margin = np.minimum(self.wrist_margin, margin[1, 5:7])
        self.wrist_steps += margin[1, 5:7] <= np.radians(1)
        self.hit = 0.0
        headers, data = self.sim.sim.get_contact_report()
        for h in headers:
            if not h.num_contact_data:
                continue
            a, b = (path(k).rsplit("/", 1)[-1] for k in (h.actor0, h.actor1))
            ca, cb = path(h.collider0), path(h.collider1)
            kind = "soft" if "_DIP_rubber_link/" in ca + cb else "rigid"
            for i in range(
                h.contact_data_offset, h.contact_data_offset + h.num_contact_data
            ):
                c = data[i]
                f = abs(sum(c.impulse[j] * c.normal[j] for j in range(3))) / self.dt
                depth = -1000 * c.separation
                if f < 1e-6 and depth <= 0:
                    continue
                key = (a, b, kind)
                self.depths[key] = max(0.0, self.depths.get(key, 0.0), depth)
                if "nail" in (a, b) and (a in self.links or b in self.links):
                    raise RuntimeError("Robot touched the nail")
                if "hammer" in (a, b):
                    other = b if a == "hammer" else a
                    if other == "nail":
                        self.hit += f
                        if f > LOAD:
                            on_face &= face_contact(
                                np.array(c.position), c.normal, face, normal, top
                            )
                    elif other.startswith("right_") and other.split("_")[1] in DIGITS:
                        self.loads[DIGITS.index(other.split("_")[1])] += f

        self.samples.append(
            (
                self.depth,
                self.hit,
                self.face,
                self.top,
                poses[self.palm, 3:].copy(),
                self.loads,
                on_face,
                self.rot.apply(AXIS),
            )
        )

    def before_step(self):
        # Sample every solved substep once. Linearly ramp the 60 Hz arm and
        # finger commands so each impact is resolved over multiple 480 Hz steps.
        if self.part:
            self.sample()
        self.part += 1
        q = self.previous + (self.sim.target - self.previous) * (self.part / 8)
        command = np.empty((1, 56), np.float32)
        command[0, self.sim.ids] = q
        self.sim.hand.set_dof_position_targets(command, np.zeros(1, np.int32))

    def step(self, q, label):
        self.part = 0
        self.previous = self.sim.target
        self.sim.step(q, label)
        self.sample()
        return label

    def move(self, q, ticks, label):
        for target in self.sim.interpolate(q, ticks):
            yield self.step(target, label)

    def pickup(self):
        sim = self.sim
        grip = sim.home.copy()
        grip[1, :7] = (
            1.4270142,
            -1.1911838,
            -0.91368043,
            -1.909324,
            1.3558896,
            0.7160581,
            -0.62059414,
        )
        grip[1, 7:] = GRASP
        opened = grip.copy()
        opened[1, [10, 13, 17, 21, 25]] -= (0.48, 0.37, 0.37, 0.37, 0.37)
        grip[1, [9, 13, 17, 21, 25]] += (0.34, 0.155, 0.13, 0.10, 0.095)
        above = opened.copy()
        above[1, :7] = (
            1.1671846,
            -1.1204582,
            -0.8900273,
            -2.1378586,
            1.4804268,
            0.7896286,
            -1.1205609,
        )
        yield from self.move(above, 90, "Reaching")
        yield from self.move(opened, 60, "Lowering")
        surround = opened + 0.64 * (grip - opened)
        yield from self.move(surround, 38, "Grasping")
        yield from self.move(grip, 37, "Grasping")
        yield from self.move(grip, 12, "Grasping")
        lift = sim.shift(grip, [[0, 0, 0], [0, 0, 0.165]])
        self.held = len(self.samples)
        yield from self.move(lift, 76, "Lifting")
        yield from self.move(lift, 18, "Lifting")

        require(self.face[2] >= 0.92 and np.all(self.loads > 0.1), "Hammer slipped")
        self.safety()

    def safety(self):
        require(self.finger_margin >= 0, "Finger joint exceeded its limit")
        require(self.wrist_steps.max() < RATE // 4, "Sustained wrist limit")
        return verify_motion(
            self.max_elbow, self.depths, self.links, worktops=("Table", "block")
        )

    def verify(self):
        depth, force, face, top, palm, loads, valid, axes = map(
            np.asarray, zip(*self.samples)
        )
        require(len(depth) == self.sim.clock, "Incomplete impact record")
        require(
            self.held is not None and np.all((loads[self.held :] > LOAD).sum(1) >= 3),
            "Hammer grip was lost",
        )
        return {
            "safety": self.safety(),
            "wrist_margin_deg": np.degrees(self.wrist_margin).tolist(),
            "finger_margin_deg": float(np.degrees(self.finger_margin)),
            "posture": verify_hand_posture(
                palm[self.held :],
                "right",
                tool_axes=axes[self.held :],
                min_web_cos=0.85,
                min_down=0.5,
            ),
            "blows": strikes(depth, force, face, top, palm, loads, valid),
            "depth_mm": self.depth * 1000,
        }

    def aim(self, height, tilt):
        # Estimate the tool-to-palm transform from the loaded grasp. The strike
        # plane runs diagonally across the bench, clear of the left arm.
        axis = self.rot.apply(AXIS)
        frame = np.stack((-axis, np.cross(-axis, self.normal), -self.normal), axis=1)
        heading = Rotation.from_euler("z", 32, degrees=True).as_matrix()
        goal = heading @ Rotation.from_euler("y", tilt, degrees=True).as_matrix()
        turn = Rotation.from_matrix(goal @ frame.T)
        target = self.top + heading @ [0.2 * (1 - np.cos(np.radians(tilt))), 0, height]
        # Lead the descending target to compensate for arm lag under load.
        if tilt < 0:
            target += (0.003, 0.013, 0)
        palm = self.sim.palms(self.sim.target)[1, :3, 3]
        shift = target + turn.apply(palm - self.face) - palm
        return self.sim.shift(
            self.sim.target, [[0, 0, 0], shift], [[0, 0, 0], turn.as_rotvec()]
        )

    def drive(self):
        carry = self.sim.target.copy()
        carry[1, :7] = (0.554, -1.338, -1.022, -1.422, 0.409, 0.335, -1.028)
        yield from self.move(carry, 90, "Turning")
        yield from self.move(carry, 18, "Turning")
        for _ in range(4):
            high = self.aim(0.137, 27)
            yield from self.move(high, 36, "Aiming")
            yield from self.move(high, 16, "Aiming")
            strike = self.aim(-0.016, -2)
            yield from self.move(strike, 14, "Striking")
            yield from self.move(strike, 2, "Checking impact")
            yield from self.move(high, 42, "Retracting")
            yield from self.move(high, 15, "Retracting")
            if self.depth >= 0.05:
                self.result = self.verify()
                return
        raise RuntimeError("Nail too high")

    def run(self, sim, index):
        if index == 0:
            yield from self.pickup()
        else:
            require(index == 1 and self.held is not None, "Pick up the hammer first")
            yield from self.drive()
