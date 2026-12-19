"""Pick up the hammer and drive the board's passive nail by contact."""

from itertools import product

import numpy as np
from pxr import Gf
from scipy.spatial.transform import Rotation

from .physics import BODY, STEP, show_pose

# Striking face and bounds in the scaled YCB hammer's frame, in metres.
FACE = np.array([-0.02539613, 0.15794383, 0.0178962])
NORMAL = np.array([0.93123037, 0.36390394, -0.01959527])
CORNERS = np.array(list(product([-0.1546, 0.0641], [-0.2269, 0.1785], [-0.0008, 0.0477])))


class Hammer:
    actions = ("Pick Up Hammer", "Drive Nail")
    target = "hammer_pair_hammer"

    def __init__(self, sim):
        self.tool = sim.view.create_rigid_body_view("/hammer")
        self.board = sim.view.create_articulation_view("/nail_board/root_joint")
        self.obj = sim.stage.GetPrimAtPath("/World/Objects/" + self.target)
        nail = sim.stage.GetPrimAtPath("/World/Objects/hammer_pair_nail_board/Model/nail")
        self.translation = nail.GetAttribute("xformOp:translate")
        self.nail_id = self.board.shared_metatype.link_names.index("nail")
        tips = [
            f"{BODY}/right_{finger}_{seg}_Link"
            for finger in ("thumb", "index", "middle", "ring", "little")
            for seg in ("MCP", "PIP", "DIP")
        ]
        hands = [
            f"{BODY}/{name}"
            for name in sim.meta.link_names
            if name.startswith(("right_", "left_")) and "connector" not in name
        ]
        self.grip = sim.view.create_rigid_contact_view("/hammer", tips)
        self.hit = sim.view.create_rigid_contact_view("/nail_board/nail", ["/hammer", *hands])
        sim.set_hand_friction(1.0, 0.9)
        self.start = float(self.tool.get_transforms()[0, 2])
        self.peak = 0.0
        self.striking = False

    def depth(self):
        return float(self.board.get_dof_positions()[0, 0])

    def show(self):
        show_pose(self.obj, self.tool.get_transforms()[0])
        self.translation.Set(Gf.Vec3d(0, 0, 0.05 - self.depth()))

    def before_step(self):
        # The impact can be shorter than a single control frame.
        forces = np.linalg.norm(self.hit.get_contact_force_matrix(STEP)[0], axis=-1)
        if not np.isfinite(forces).all() or forces[1:].sum() > 1.0:
            raise RuntimeError("Hand touched the nail")
        if not self.striking and self.depth() > 0.003:
            raise RuntimeError("Nail moved before the stroke")
        self.impact = forces[0]
        self.peak = max(self.peak, self.impact)

    def check_grip(self):
        pose = self.tool.get_transforms()[0]
        lift = pose[2] - self.start
        clearance = lift + Rotation.from_quat(pose[3:]).apply(CORNERS)[:, 2].min() + 0.0007668
        forces = np.linalg.norm(self.grip.get_contact_force_matrix(STEP)[0], axis=-1)
        if not (
            lift >= 0.045
            and clearance >= 0.015
            and forces[:3].sum() >= 0.15
            and forces[3:].sum() >= 0.15
        ):
            raise RuntimeError("Hammer slipped")

    def face(self):
        pose = self.tool.get_transforms()[0]
        rot = Rotation.from_quat(pose[3:])
        return pose[:3] + rot.apply(FACE), rot.apply(NORMAL)

    def nail_top(self):
        return self.board.get_link_transforms()[0, self.nail_id, :3] + [0, 0, 0.088]

    def place(self, sim, height, ticks, label):
        # Correct for slip and rotate about the measured hammer face, keeping it on axis.
        face, normal = self.face()
        travel = self.nail_top() + [0, 0, height] - face
        radius = sim.palms(sim.target)[1, :3, 3] - face
        turn = Rotation.align_vectors([0, 0, -1], normal)[0].as_rotvec()
        last = 0.0
        for t in np.arange(1, ticks + 1) / ticks:
            u = t**3 * (10 + t * (6 * t - 15))
            delta = u - last
            last = u
            axis = turn * delta
            new = Rotation.from_rotvec(axis).apply(radius)
            shift = travel * delta + new - radius
            q = sim.shift(sim.target, [[0, 0, 0], shift], [[0, 0, 0], axis])
            radius = new
            yield sim.step(q, label)

    def pickup(self, sim):
        # The thumb opposes the index and middle fingers across the angled handle.
        opened = sim.home.copy()
        opened[1, :7] = (0.738668, -1.198939, -0.20275, -0.129108, 1.585302, -0.877299, 1.57079)
        opened[1, 7:12] = (0.00001, 0.706656, 1.29053, 1.341736, -0.15999)
        opened[1, 12:16] = (0.52359, 0.443816, 0.062426, 1.59715)
        opened[1, 16:20] = (0.43015, 0.417625, 0.019154, 1.389882)
        opened[1, 20:] = 0
        closed = opened.copy()
        closed[1, 7:12] = (0.00001, 0.8898, 1.32919, 0.774494, -0.15999)
        closed[1, 12:16] = (0.458498, 0.247375, 1.577459, 0.444189)
        closed[1, 16:20] = (0.278771, 0.284348, 1.123469, 0.895307)
        high = sim.shift(sim.home, [[0, 0, 0], [0, 0, 0.1]])
        pre = sim.shift(opened, [[0, 0, 0], [0, 0.03, 0.1]])
        yield from sim.move(high, 120, "Raising")
        yield from sim.move(pre, 120, "Reaching")
        yield from sim.move(opened, 120, "Lowering")
        yield from sim.move(closed, 150, "Grasping")
        lift = sim.shift(closed, [[0, 0, 0], [0, 0, 0.25]])
        yield from sim.move(lift, 300, "Lifting")
        self.check_grip()

    def run(self, sim, index):
        if index == 0:
            yield from self.pickup(sim)
            return
        yield from sim.translate([[0, 0, 0], [0, 0, 0.15]], 120, "Raising")
        self.check_grip()
        goal = sim.target.copy()
        goal[1, :7] = (0.83969, -1.071756, -0.599281, -1.784445, -1.423041, -0.526515, -0.360381)
        yield from sim.move(goal, 180, "Turning")
        self.check_grip()
        for _ in range(6):
            for _ in range(3):
                yield from self.place(sim, 0.12, 120, "Aiming")
                face, normal = self.face()
                error = np.linalg.norm(face[:2] - self.nail_top()[:2])
                if error < 0.008:
                    break
            if error > 0.012 or normal[2] > -0.9:
                raise RuntimeError("Head missed the nail")
            self.peak = 0.0
            self.striking = True
            yield from self.place(sim, -0.026, 48, "Striking")
            yield from sim.move(sim.target, 8, "Checking impact")
            if self.peak < 0.05:
                raise RuntimeError("No hammer impact")
            yield from self.place(sim, 0.18, 120, "Retracting")
            self.check_grip()
            self.before_step()
            if self.depth() >= 0.05 and self.impact < 0.05:
                return
        raise RuntimeError("Nail too high")
