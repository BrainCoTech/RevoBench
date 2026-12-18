"""Hold two free dice and level the requested pips using measured face normals."""

import numpy as np
from scipy.spatial.transform import Rotation

from .motion import forward
from .physics import BODY, STEP, show_pose

# Texture order on both dice: 1/6 on ±X, 2/5 on ±Y and 3/4 on ±Z.
NORMALS = np.vstack((np.eye(3), -np.eye(3)[::-1]))
# Inverse-kinematic seeds for the six faces. Mirroring the grasp exchanges 2 and 5.
ARMS = np.array(
    [
        [1.631919, -1.447344, -1.296894, -2.370104, -1.867919, -0.500175, 0.705840],
        [1.433086, -0.622683, -1.482368, -1.855834, -1.406950, 0.403187, -0.348617],
        [1.183212, -1.599846, -1.336246, -1.416465, -1.888277, 0.690000, -1.140000],
        [2.129027, 1.180200, -1.957504, -1.374185, -1.428913, 0.957200, -1.035558],
        [1.691384, 0.516723, -1.579361, -2.363904, 0.792453, 0.448237, 0.091906],
        [1.349771, -0.348358, -1.460142, -1.999244, -0.234607, -0.165811, -0.242752],
    ]
)
# Initial three-finger grip shared by the mirrored hands.
# fmt: off
GRIP = np.array([
    .751617, .696640, .406741, 1.116652, .975897,
    -.081024, .736382, .771864, .233220,
    -.050830, .799209, .921199, .166980,
    .01, .55, .87, .58, .05, .62, .9, .65,
])
# fmt: on


class Dice:
    actions = ("Turn",)
    target = "Both dice"
    faces = (2, 5)

    def __init__(self, sim):
        self.dice = [sim.view.create_rigid_body_view("/die_" + k) for k in "ab"]
        self.models = [sim.stage.GetPrimAtPath("/World/Objects/die_" + k) for k in "ab"]
        tips = [
            f"{BODY}/{side}_{finger}_DIP_Link"
            for side in ("left", "right")
            for finger in ("thumb", "index", "middle")
        ]
        self.contacts = sim.view.create_rigid_contact_view(
            tips, [["/die_a"]] * 3 + [["/die_b"]] * 3
        )
        # Match the scene's initial grasp once. Only joint targets change during a turn.
        sim.target = np.tile(np.r_[ARMS[0], GRIP], (2, 1))
        command = np.empty((1, 56), np.float32)
        command[0, sim.ids] = sim.target
        sim.hand.set_dof_positions(command, np.array([0], np.int32))
        sim.hand.set_dof_position_targets(command, np.array([0], np.int32))

    def show(self):
        for model, die in zip(self.models, self.dice):
            show_pose(model, die.get_transforms()[0])

    def rotations(self):
        return Rotation.from_quat([d.get_transforms()[0, 3:] for d in self.dice])

    def up(self):
        heights = self.rotations().as_matrix()[:, 2] @ NORMALS.T
        return tuple((heights.argmax(axis=1) + 1).tolist())

    def run(self, sim, index):
        left, right = self.faces
        normals = NORMALS[np.array(self.faces) - 1]
        goal = sim.target.copy()
        if sim.clock == 0:
            goal[:, [8, 9, 13, 17]] += [0.019, 0.0266, 0.0152, 0.0152]
            for _ in range(24):
                yield sim.step(goal, "Gripping")
            goal = goal.copy()
        goal[:, :7] = ARMS[[(0, 4, 2, 3, 1, 5)[left - 1], right - 1]]
        ticks = max(68, int(46 * np.max(np.abs(goal - sim.target))))
        for q in sim.interpolate(goal, ticks):
            a, b = self.up()
            yield sim.step(q, f"Turning  ·  L {a}   R {b}")
        for _ in range(12):
            yield sim.step(goal, "Settling")

        # Correct small rotations in the grip with the arm's angular Jacobian.
        correction = np.cross(self.rotations().apply(normals), [0, 0, 1])
        level = goal.copy()
        for i, (links, axes, _) in enumerate(sim.arms):
            chain = forward(links, axes, goal[i, :7] - sim.home[i, :7])
            jac = (chain[:, :2, 2] * axes[:, 2:3]).T
            level[i, :7] += np.linalg.lstsq(jac, correction[i, :2], rcond=None)[0]
        level = np.clip(level, *sim.bounds.transpose(2, 0, 1))
        yield from sim.move(level, 22, "Leveling")
        for _ in range(15):
            yield sim.step(level, "Checking grip")
        forces = np.linalg.norm(self.contacts.get_contact_force_matrix(STEP), axis=-1)
        if (forces.reshape(2, 3) > 0.05).sum(axis=1).min() < 2:
            raise RuntimeError("Die slipped")
        if self.rotations().apply(normals)[:, 2].min() < 0.985:
            raise RuntimeError("Die off target")
