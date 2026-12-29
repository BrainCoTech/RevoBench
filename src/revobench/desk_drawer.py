"""Clear the drawer path, hook the handle, stow the stationery and push the drawer shut."""

import numpy as np
from scipy.spatial.transform import Rotation

from .desk_stationery import DeskContacts
from .fruit_basket import fingers
from .physics import BODY, INDEX_PADS, INDEX_POSE, STEP, show_pose
from .stack import ARM

CLOSED = 0.56
TRAVEL = 0.18
# Centers of a flat eraser and stapler in their separate felt-lined compartments.
SLOTS = np.array([[-0.073, 0.086, 0.018], [0.073, 0.086, 0.030]])


class DeskDrawer:
    robot = "tabletop_revotron"
    actions = ("Clear Paper", "Open Drawer", "Store Eraser", "Store Stapler", "Close Drawer")
    targets = ("paper_ball_2", "drawer", "eraser", "pocket_stapler", "drawer")
    target = targets[0]

    def __init__(self, sim):
        self.guard = DeskContacts(sim)
        self.before_step = self.guard.sample
        sim.set_hand_friction(0.95, 0.85)
        paths = ["/" + name for name in self.targets[:4]]
        self.items = [sim.view.create_rigid_body_view(p) for p in paths]
        self.bin = sim.view.create_rigid_body_view("/desktop_canister")
        self.pot = sim.stage.GetPrimAtPath("/World/Objects/desktop_canister")
        self.models = [sim.stage.GetPrimAtPath("/World/Objects" + p) for p in paths]
        tips = [
            f"{side}_{finger}_DIP_Link"
            for side in ("left", "right")
            for finger in ("thumb", "index", "middle", "ring", "little")
        ]
        links = tips + [
            n
            for n in sim.meta.link_names
            if n.startswith(("left_", "right_", "Link")) and n not in tips
        ]
        self.contact = sim.view.create_rigid_contact_view(
            paths, [[f"{BODY}/{n}" for n in links]] * len(paths)
        )
        self.support = sim.view.create_rigid_contact_view(
            [paths[0], *paths[2:]], [["/desktop_canister"], ["/drawer"], ["/drawer"]]
        )

    def poses(self):
        return np.array([body.get_transforms()[0] for body in self.items])

    def force(self):
        return np.linalg.norm(self.contact.get_contact_force_matrix(STEP), axis=2)

    def show(self):
        show_pose(self.pot, self.bin.get_transforms()[0])
        for model, pose in zip(self.models, self.poses()):
            show_pose(model, pose)

    def slide(self, sim, opening):
        def point(y, z):
            q = sim.home.copy()
            q[1] = INDEX_POSE[1]
            q[1, 16:] = [0, 1.27, 1.33, 0.90] * 3
            return sim.shift(q, [np.zeros(3), [0.024 if opening else 0.034, y, z] - INDEX_PADS[1]])

        start, end = (0.519, 0.32) if opening else (0.28, 0.483)
        yield from sim.move(point(start, 0.971 if opening else 0.929), 75, "Approach")
        yield from sim.move(point(start, 0.892), 36, "Engage")
        load = 0
        for label in sim.translate(
            [[0, 0, 0], [0, end - start, 0]], 95, "Pull" if opening else "Push"
        ):
            load += self.force()[1, 6] > 0.08
            yield label
        yield from sim.move(point(end + 0.012 if opening else end, 0.957), 38, "Withdraw")
        yield from sim.move(sim.home, 69, "Return")
        if load < 14:
            raise RuntimeError("Missed handle")

    def run(self, sim, index):
        yield from sim.move(sim.home, 10, "Settle")
        if index:
            self.check(index - 1)
        if index in (1, 4):
            yield from self.slide(sim, index == 1)
        else:
            yield from self.stow(sim, index)
        for label in sim.move(sim.home, 22, "Check drawer"):
            self.check(index)
            yield label
        self.result = self.guard.verify()

    def check(self, index):
        # Recheck previously stowed items after every step, including the closing stroke.
        poses = self.poses()
        expected = CLOSED if index in (0, 4) else CLOSED - TRAVEL
        velocity = np.array([obj.get_velocities()[0] for obj in self.items])
        if (
            abs(poses[1, 1] - expected) > 0.004
            or self.force().max() > 0.05
            or np.linalg.norm(velocity[:, :3], axis=1).max() > 0.01
            or np.linalg.norm(velocity[:, 3:], axis=1).max() > 0.12
        ):
            raise RuntimeError("Drawer must settle with both hands clear")
        paper_load, *loads = self.support.get_contact_force_matrix(STEP)[:, 0, 2]
        x, y, z = poses[0, :3]
        if np.hypot(x - 0.435, y - 0.455) > 0.05 or not 0.85 < z < 0.88 or paper_load < 0.1:
            raise RuntimeError("Clear paper from the drawer path")
        for i, slot in enumerate(SLOTS[: max(0, index - 1)]):
            p = poses[i + 2]
            if (
                not np.all(abs(p[:3] - poses[1, :3] - slot) < [0.008, 0.018, 0.002])
                or Rotation.from_quat(p[3:]).magnitude() > np.deg2rad(7)
                or loads[i] < 0.2
            ):
                raise RuntimeError(f"Check {self.targets[i + 2]} placement")

    def stow(self, sim, index):
        paper = index == 0
        side = 1 if paper else index - 2
        sign = 2 * side - 1
        seed = sim.home.copy()
        seed[side, :7] = ARM
        start = self.poses()[index]
        reference = np.array([sign * 0.162, 0.565, 0.868])
        palm = sim.palms(seed)[side, :3, 3]
        offset = palm - reference
        yaw = 0 if paper else Rotation.from_quat(start[3:]).as_euler("xyz")[2]
        grip = 1.01 if paper else 1.12
        pick = start[:3] + [0, 0, 0.014]

        def pads(close):
            hand = fingers(close)
            hand[1] -= 0.005
            hand[5] = -0.166
            # The curled pinky must stay outside the ring finger during withdrawal.
            hand[-4] = -0.055
            return hand

        def grasp(point, close=0):
            turn = Rotation.from_rotvec([0, 0, yaw])
            d, r = np.zeros((2, 2, 3))
            d[side] = point + turn.apply(offset) - palm
            r[side] = turn.as_rotvec()
            q = sim.shift(seed, d, r)
            q[side, 7:] = pads(close)
            return q

        yield from sim.move(grasp(pick + [0, 0, 0.105]), 72, "Approach")
        yield from sim.move(grasp(pick), 45, "Reach")
        yield from sim.move(grasp(pick, grip), 42, "Pinch")
        yield from sim.move(sim.target, 15, "Secure")
        yield from sim.move(grasp(pick + [0, 0, 0.136], grip), 55, "Lift")
        yield from sim.move(sim.target, 12, "Check grip")
        if self.poses()[index, 2] < start[2] + 0.1:
            raise RuntimeError("Lift stationery clear of the tray")

        def steer(goal):
            p = self.poses()[index]
            base = sim.palms(sim.target)[side, :3, 3]
            turn = Rotation.from_quat(p[3:]).inv()
            d, r = np.zeros((2, 2, 3))
            d[side] = goal + turn.apply(base - p[:3]) - base
            r[side] = turn.as_rotvec()
            return sim.shift(sim.target, d, r)

        # Re-level the part from its measured pose before it passes the wall.
        if paper:
            placement = self.bin.get_transforms()[0, :3] + [-0.016, 0.0, 0.042]
        else:
            placement = self.poses()[1, :3] + SLOTS[side]
        for height, ticks, stage in (
            (0.105, 58, "Carry"),
            (0.036, 36, "Lower"),
            (0.009, 24, "Align"),
            (0.003, 18, "Align"),
        ):
            goal = placement + [0, 0, height]
            if paper:
                # A long joint-space chord would dip through the near rim.
                delta = goal - self.poses()[index, :3]
                motion = sim.translate([[0, 0, 0], delta], 90 if stage == "Carry" else ticks, stage)
            else:
                motion = sim.move(steer(goal), ticks, stage)
            for label in motion:
                f = self.force()[index, side * 5 : side * 5 + 3]
                if f[0] < 0.1 or f[1:].max() < 0.1:
                    raise RuntimeError("Lost grip before release")
                yield label
        release = sim.target.copy()
        release[side, 7:] = pads(0.55 if paper else 0.2)
        yield from sim.move(release, 30, "Release")
        delta = np.zeros((2, 3))
        delta[side, 2] = 0.115
        yield from sim.move(sim.shift(release, delta), 40, "Withdraw")
        yield from sim.move(sim.home, 72, "Return")
