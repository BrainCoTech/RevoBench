"""Reorient two freely moving dice with a shared, palm-up finger policy."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation

from .physics import BODY, STEP, joint_names, show_pose

POLICY = Path(__file__).with_name("policies") / "double_dice_reorient"
ONE = np.array([0], np.int32)
# Texture order on both dice: 1/6 on ±X, 2/5 on ±Y and 3/4 on ±Z.
NORMALS = np.vstack((np.eye(3), -np.eye(3)[::-1]))
# Mirroring the grasp across the robot's sagittal plane exchanges +Y and -Y.
MIRROR = (0, 4, 2, 3, 1, 5)

# One elbow-down arm pose for every goal. Match the authored initial grasp.
ARM = [1.631919, -1.447344, -1.296894, -2.370104, -1.867919, -0.500175, 0.705840]
# fmt: off
START = np.array([
    .751617, .696640, .406741, 1.116652, .975897,
    -.081024, .736382, .771864, .233220,
    -.050830, .799209, .921199, .166980,
    .01, .55, .87, .58, .05, .62, .9, .65,
])
# fmt: on


def phase(step, duration):
    """Two smooth features per phase for the linear policy trained in PhysX."""
    t = np.clip(step / np.maximum(duration, 1), 0, 1)
    progress = (0.5 - 0.5 * np.cos(np.pi * t)).astype(np.float32)
    return np.column_stack((progress, np.sin(np.float32(np.pi) * progress)))


class Policy:
    """Run both instances of the single-hand actor in one CPU batch."""

    def __init__(self):
        cfg = self.cfg = json.loads((POLICY / "config.json").read_text(encoding="utf8"))
        if (
            cfg["joint_names"] != list(joint_names("right"))[7:]
            or cfg["control_hz"] != 30
            or cfg["viewer_hz"] != 60
            or cfg["physics_hz"] != round(1 / STEP)
        ):
            raise ValueError("Incompatible die policy")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.net = ort.InferenceSession(
            str(POLICY / "policy.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def reset(self, faces):
        left, right = faces
        self.goals = np.array([MIRROR[left - 1], right - 1])
        self.roll, self.close, self.begin, self.end = (
            np.asarray(self.cfg[key])[self.goals]
            for key in ("roll_steps", "close_steps", "feedback_start", "feedback_end")
        )
        self.error = np.zeros((2, 3))
        self.offsets = np.stack(
            [self.clearance(i, side) for i, side in enumerate(("left", "right"))], axis=1
        )

    def clearance(self, i, side):
        """Finger offsets fitted at 0.95/0.85 friction, in mirrored goal order."""
        # Hold both grasps through the longest feedback window. The two
        # hands share the actor but need slightly different pad clearances.
        ticks = np.arange(1, max(self.cfg["feedback_end"]) + 1)
        offsets = np.zeros((len(ticks), 21))
        goal = self.cfg["clearance_rad"][self.goals[i]]
        if not goal:
            return offsets
        # Fan the two unused fingers away from the rolling middle finger.
        offsets[:, [13, 17]] = np.minimum(ticks / 9, 1)[:, None] * goal["spread"]
        fit = goal[side]
        grip = offsets[:, :13]
        if "roll" in fit:
            progress, arc = phase(ticks, self.roll[i]).astype(float).T
            grip += progress[:, None] * fit["roll"] + arc[:, None] * fit["arc"]
        if "settle" in fit:
            close = phase(ticks - self.roll[i], 13)[:, 0].astype(float)
            grip += close[:, None] * fit["settle"]
        for start, end, delta in fit.get("ramps", ()):
            t = np.clip((ticks - start) / (end - start), 0, 1)
            grip += (0.5 - 0.5 * np.cos(np.pi * t))[:, None] * delta
        return offsets

    def command(self, step, up):
        # Up is measured in each die's local frame. The two reflected grasps
        # share a policy, including its learned gains for correcting tilt.
        up = up.copy()
        up[0, 1] *= -1
        cfg = self.cfg
        active = (self.begin <= step) & (step < self.end)
        delta = NORMALS[self.goals] - up
        limit = cfg["error_clip"]
        integral = cfg["feedback_decay"] * self.error + cfg["feedback_rate"] * np.clip(
            delta, -limit, limit
        )
        bound = cfg["integral_clip"]
        self.error[active] = np.clip(integral[active], -bound, bound)
        # Keep measured error in float64, as in training. The actor casts
        # its phase features and joint targets to float32 internally.
        obs = np.column_stack(
            (
                np.eye(6)[self.goals],
                phase(step + 1, self.roll),
                phase(step + 1 - self.roll, self.close),
                self.error,
            )
        )
        q = self.net.run(["actions"], {"obs": obs})[0]
        if q.shape != (2, 21) or not np.isfinite(q).all():
            raise ValueError("Invalid die policy command")
        return q


class Dice:
    actions = ("Turn",)
    target = "Both dice"
    faces = (2, 5)

    def __init__(self, sim):
        sim.set_hand_friction(0.95, 0.85)
        self.policy = Policy()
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
        # Match the authored grasp before the first contact step.
        sim.target = np.tile(np.r_[ARM, START], (2, 1))
        command = np.empty((1, 56), np.float32)
        command[0, sim.ids] = sim.target
        sim.hand.set_dof_positions(command, ONE)
        sim.hand.set_dof_velocities(np.zeros_like(command), ONE)
        sim.hand.set_dof_position_targets(command, ONE)

    def show(self):
        for model, die in zip(self.models, self.dice):
            show_pose(model, die.get_transforms()[0])

    def rotations(self):
        return Rotation.from_quat([d.get_transforms()[0, 3:] for d in self.dice])

    def up(self):
        heights = self.rotations().as_matrix()[:, 2] @ NORMALS.T
        return tuple((heights.argmax(axis=1) + 1).tolist())

    def run(self, sim, index):
        # The viewer retains the session between clicks. Each Turn is a new
        # episode from the authored one-up grasp, with fresh PhysX contacts.
        if sim.clock:
            sim.close()
            sim.__init__(sim.stage, sim.edits, "double_dice_reorient", type(self))
            sim.task.faces = self.faces
            yield from sim.task.run(sim, index)
            return
        policy = self.policy
        policy.reset(self.faces)
        q = sim.target.copy()
        q[:, 7:] = policy.cfg["pinch_rad"]
        for _ in range(8):
            yield sim.step(q, "Cradling")
        low, high = sim.bounds[:, 7:].transpose(2, 0, 1)
        # Hold each 30 Hz command for two 60 Hz frames (16 PhysX substeps).
        for step, offset in enumerate(policy.offsets):
            up = self.rotations().as_matrix()[:, 2]
            q = q.copy()
            q[:, 7:] = np.clip(policy.command(step, up) + offset, low, high)
            a, b = (up @ NORMALS.T).argmax(axis=1) + 1
            for _ in range(2):
                yield sim.step(q, f"Rolling  ·  L {a}   R {b}")
        normals = NORMALS[np.asarray(self.faces) - 1]
        for tick in range(20):
            yield sim.step(q, "Checking grip")
            if tick >= 14:
                forces = self.contacts.get_contact_force_matrix(STEP)
                contact = np.linalg.norm(forces, axis=-1).reshape(2, 3)
                if (contact > 0.05).sum(axis=1).min() < 2:
                    raise RuntimeError("Die slipped")
                if self.rotations().apply(normals)[:, 2].min() < 0.985:
                    raise RuntimeError("Die off target")
