"""Test the fourth row with the right index, then pinch and stack with the left hand."""

import numpy as np
from scipy.spatial.transform import Rotation

from .physics import BODY, STEP, show_pose

STILL = (0, 0, 0)
# Joint seeds for the right index at the first end face and the open left pinch.
PROBE = (0.668554, -0.751016, -0.086306, -1.164111, 0.671332, -0.697956, 0.36436)
RECEIVE = (1.563076, -1.367508, -1.263061, -1.63019, 0.372479, 0.277436, -0.17654)
OPEN = (0.691913, 0.675672, 0.502279, 0.607008, 0.996497, 0.056209, 0.142088, 0.678019, 0.748687)
GRIP = (0.264651, 0.759057, 1.109272, 0.542926, 0.029954, 0.07266, 0.197172, 1.415794, -0.044445)


class Jenga:
    actions = ("Probe", "Extract", "Stack")
    target = "b_3_0"

    def __init__(self, sim):
        sim.set_hand_friction(1.2, 1.0)
        self.blocks = sim.view.create_rigid_body_view("/b_*")
        names = self.blocks.prim_paths
        self.models = [sim.stage.GetPrimAtPath("/World/Objects" + n) for n in names]
        self.start = self.blocks.get_transforms()[:, :3].copy()
        row = [f"/b_3_{i}" for i in range(3)]
        self.ids = [names.index(name) for name in row]
        tips = [f"{BODY}/{n}_DIP_Link" for n in ("right_index", "left_thumb", "left_index")]
        self.contact = sim.view.create_rigid_contact_view(tips, [row] * 3)

    def show(self):
        for model, pose in zip(self.models, self.blocks.get_transforms()):
            show_pose(model, pose)

    def force(self):
        return np.linalg.norm(self.contact.get_contact_force_matrix(STEP), axis=-1)

    def pose(self):
        return self.blocks.get_transforms()[self.ids[self.slot]].astype(float)

    def probe(self, sim):
        seed = sim.home.copy()
        fingers = [0.45, 0.85, 0.4, 0.35, 0.35, *([0] * 4)] + [0, 1.38, 1.45, 1.15] * 3
        seed[1] = [*PROBE, *fingers]

        def right(x, z=0):
            return sim.shift(seed, [STILL, [x, 0.0356 * self.slot, z]])

        self.slot = 0
        yield from sim.move(right(0.091, 0.067), 120, "Approaching tower")
        for slot in range(3):
            self.slot = slot
            self.target = f"b_3_{slot}"
            yield from sim.move(right(0.070), 45, "Aligning")
            yield from sim.move(right(0.014), 33, "Approaching block")
            peak = 0
            for n in range(90):
                label = "Pushing" if self.pose()[0] < -0.010 else "Testing resistance"
                yield sim.step(right(0.014 - 0.00065 * n), label)
                peak = max(peak, self.force()[0, slot])
                if peak > 3 or self.pose()[0] < -0.035:
                    break
            yield from sim.move(right(0.070), 52, "Withdrawing")
            if 0.15 <= peak <= 3 and self.pose()[0] <= -0.032:
                break
        else:
            raise RuntimeError("No loose block found")
        yield from sim.move(right(0.090, 0.060), 48, "Clearing tower")
        yield from sim.move(sim.home, 112, "Returning home")

    def extract(self, sim):
        # Fit the open grasp to the measured block frame after the push.
        q = sim.home.copy()
        q[0] = [*RECEIVE, *OPEN] + [0, 1.3, 1.3, 0.8] * 3
        p = self.pose()
        block = Rotation.from_quat(p[3:])
        palm = sim.palms(q)[0]
        goal = p[:3] + block.apply([-0.1416317, -0.1086027, 0.0524654])
        wrist = block * Rotation.from_quat([-0.7400298, 0.3339861, 0.0688996, 0.5797086])
        turn = (wrist * Rotation.from_matrix(palm[:3, :3]).inv()).as_rotvec()
        q = sim.shift(q, [goal - palm[:3, 3], STILL], [turn, STILL])
        yield from sim.move(sim.shift(q, [[-0.095, 0, 0.075], STILL]), 100, "Approaching")
        yield from sim.move(sim.shift(q, [[-0.075, 0, 0], STILL]), 52, "Lowering")
        yield from sim.translate([[0.075, 0, 0], STILL], 60, "Aligning pinch")
        q = sim.target.copy()
        q[0, 7:16] = GRIP
        yield from sim.move(q, 66, "Pinching")
        yield from sim.move(q, 12, "Checking grip")
        if self.force()[1:, self.slot].min() < 3:
            raise RuntimeError("Pinch failed")
        yield from sim.translate([[-0.145 - self.pose()[0], 0, 0], STILL], 87, "Pulling")
        if self.pose()[0] > -0.110 or self.force()[1:, self.slot].min() < 0.25:
            raise RuntimeError("Block not held clear")

    def stack(self, sim):
        yield from sim.translate([[0, 0, 0.155], STILL], 85, "Lifting")
        # Recompute the palm goal as the block slips in the pinch. The block
        # origin is on its bottom face, 10.2 mm from the centre.
        for gap, yaw, ticks in ((0.07, -45, 132), (0.008, 0, 72), (0.001, 0, 48), (0.0001, 0, 36)):
            if self.force()[1:, self.slot].min() < 0.25:
                raise RuntimeError("Grip slipped")
            p = self.pose()
            rot = Rotation.from_quat(p[3:]).as_matrix()
            axis = rot[:, 0]
            cross = np.cross(axis, [0, 0, -1])
            tilt = np.arccos(np.clip(-axis[2], -1, 1)) / max(1e-8, np.linalg.norm(cross))
            turn = Rotation.from_euler("z", yaw, degrees=True) * Rotation.from_rotvec(cross * tilt)
            center = p[:3] + rot[:, 2] * 0.0102
            palm = sim.palms(sim.target)[0, :3, 3]
            goal = [0, 0.52, 1.022 + gap] + turn.apply(palm - center)
            q = sim.shift(sim.target, [goal - palm, STILL], [turn.as_rotvec(), STILL])
            yield from sim.move(q, ticks, "Turning upright" if yaw else "Placing on end")
        q = sim.target.copy()
        q[0, 7:16] = OPEN
        yield from sim.move(q, 40, "Releasing")
        yield from sim.translate([[-0.11, -0.018, 0.025], STILL], 60, "Withdrawing")
        yield from sim.move(sim.home, 140, "Returning home")
        for _ in range(25):
            yield sim.step(sim.home, "Checking tower")
            poses = self.blocks.get_transforms()
            i = self.ids[self.slot]
            rot = Rotation.from_quat(poses[:, 3:]).as_matrix()
            center = poses[i, :3] + rot[i, :, 2] * 0.0102
            drift = np.delete(poses[:, :3] - self.start, i, axis=0)
            if (
                abs(rot[i, 2, 0]) < np.cos(np.deg2rad(8))
                or np.linalg.norm(center[:2] - [0, 0.52]) > 0.024
                or abs(center[2] - 1.022) > 0.004
                or np.linalg.norm(drift[:, :2], axis=1).max() > 0.015
                or drift[:, 2].min() < -0.008
                or np.delete(rot[:, 2, 2], i).min() < np.cos(np.deg2rad(6))
                or self.force().sum() > 0.15
            ):
                raise RuntimeError("Tower unstable")

    def run(self, sim, index):
        yield from (self.probe, self.extract, self.stack)[index](sim)
