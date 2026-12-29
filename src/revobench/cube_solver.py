"""Plan from measured cubelets. Only the planner rounds poses to quarter turns."""

import numpy as np
from scipy.spatial.transform import Rotation

FACE_NAMES = ("pX", "nX", "pY", "nY", "pZ", "nZ")
FACE_LETTERS = "RLBFUD"
# fmt: off
BALL_NAMES = (
    "pX_pY", "nY_pX", "nX_pY", "nX_nY", "pX_pZ", "nZ_pX", "nX_pZ", "nX_nZ",
    "pY_pZ", "nZ_pY", "nY_pZ", "nY_nZ", "pX_pY_pZ", "nZ_pX_pY", "nY_pX_pZ",
    "nY_nZ_pX", "nX_pY_pZ", "nX_nZ_pY", "nX_nY_pZ", "nX_nY_nZ",
)
# fmt: on
NORMAL = np.repeat(np.eye(3), 2, axis=0) * np.tile([[1], [-1]], (3, 1))
HOME = np.array([sum(NORMAL[FACE_NAMES.index(n)] for n in s.split("_")) for s in BALL_NAMES])
QUARTER = np.pi / 2
FRAMES = Rotation.create_group("O").as_quat()[:, [3, 0, 1, 2]]
FLIP, TURN = 0, 1

# Sticker order and viewing axes in Kociemba's face convention.
ORDER = "URFDLB"
SOLVED_FACELETS = "".join(f * 9 for f in ORDER)
RIGHT = NORMAL[[0, 2, 0, 0, 3, 1]]
DOWN = NORMAL[[3, 5, 5, 2, 5, 5]]
BLOCK, COLOR = np.where(HOME @ NORMAL.T == 1)


def rotation(quat):
    return Rotation.from_quat(quat[..., [1, 2, 3, 0]])


def wrap_angles(value):
    return (value + np.pi) % (2 * np.pi) - np.pi


def world_rotations(poses):
    """Reject a bad physics sample before it reaches the rails, planner or display."""
    quat = poses[..., 3:]
    if not np.isfinite(poses).all() or np.any(np.sum(quat * quat, axis=-1) < 1e-12):
        raise RuntimeError("Invalid PhysX cube pose")
    return Rotation.from_quat(quat)


def read_state(poses):
    """PhysX core, six centers and twenty pieces to six angles and twenty wxyz quats."""
    world = world_rotations(poses)
    local = world[0].inv() * world[1:]
    angles = (local[:6].as_rotvec() * NORMAL).sum(1)
    pieces = local[6:].as_quat(canonical=True)[:, [3, 0, 1, 2]]
    return np.r_[wrap_angles(angles), pieces.ravel()]


def dof_positions(state, names):
    """Reset-only. PhysX center hinges all use positive axes, even on negative faces."""
    values = dict(zip(FACE_NAMES, state[:6] * NORMAL.sum(1)))
    for name, xyz in zip(BALL_NAMES, rotation(state[6:].reshape(20, 4)).as_rotvec()):
        values.update({f"{name}:{i}": v for i, v in enumerate(xyz)})
    return np.array([values[n] for n in names], dtype=np.float32)


def turn(state, face, angle):
    result = state.copy()
    pieces = rotation(state[6:].reshape(20, 4))
    layer = pieces.apply(HOME) @ NORMAL[face] > 0.5
    if layer.sum() != 8:
        raise ValueError("Incomplete layer")
    moved = Rotation.from_rotvec(NORMAL[face] * angle) * pieces[layer]
    result[6:].reshape(20, 4)[layer] = moved.as_quat()[:, [3, 0, 1, 2]]
    result[face] += angle
    return result


def scramble(seed, steps=3):
    rng = np.random.default_rng(seed)
    state = np.zeros(86)
    state[6::4] = 1
    face = -1
    for _ in range(steps):
        face = rng.choice([i for i in range(6) if i != face])
        state = turn(state, face, rng.choice([-1, 1]) * QUARTER)
    return turn(state, 0, QUARTER) if to_facelets(state) == SOLVED_FACELETS else state


def aligned(state, tolerance=0.25):
    if not np.isfinite(state).all():
        raise ValueError("Invalid cube state")
    angles = np.rint(state[:6] / QUARTER) * QUARTER
    dots = np.abs(state[6:].reshape(20, 4) @ FRAMES.T)
    if np.linalg.norm(angles - state[:6]) > tolerance or dots.max(1).min() < np.cos(tolerance / 2):
        raise ValueError("Cube layers are not aligned")
    return np.r_[angles, FRAMES[dots.argmax(1)].ravel()]


def to_facelets(state, tolerance=0.25):
    pieces = rotation(aligned(state, tolerance)[6:].reshape(20, 4))
    xyz = pieces.apply(HOME)[BLOCK]
    outward = pieces[BLOCK].apply(NORMAL[COLOR])
    faces = (outward @ NORMAL[[4, 0, 3, 5, 1, 2]].T).argmax(1)
    offsets = np.rint((xyz * (3 * DOWN[faces] + RIGHT[faces])).sum(1)).astype(int)
    stickers = np.array(list(SOLVED_FACELETS))
    slots = faces * 9 + 4 + offsets
    if len(np.unique(slots)) != 48:
        raise ValueError("Overlapping cubelets")
    stickers[slots] = np.array(list(FACE_LETTERS))[COLOR]
    return "".join(stickers)


def solve(state):
    import kociemba

    stickers = to_facelets(state)
    if stickers == SOLVED_FACELETS:
        return []
    moves = []
    for token in kociemba.solve(stickers).split():
        move = FACE_LETTERS.index(token[0]), QUARTER if token.endswith("'") else -QUARTER
        moves.extend([move] * (2 if token.endswith("2") else 1))
    for move in moves:
        state = turn(state, *move)
    if to_facelets(state) != SOLVED_FACELETS:
        raise RuntimeError("Invalid cube solution")
    return moves


class Tracker:
    """At 20 Hz, require three aligned observations before changing subgoals."""

    def __init__(self, state, quat):
        self.turn_count = self.flip_count = 0
        self.solved = False
        self._goal(state, quat, replan=True)

    def _goal(self, state, quat, replan=False):
        self.steps = self.held = self.idle = 0
        self.reference = state[:6].copy()
        self.orientation = quat.copy()
        pose = aligned(state)
        if replan:
            self.plan = solve(pose)
            self.index = 0
        if self.index == len(self.plan):
            if to_facelets(state, 0.22) != SOLVED_FACELETS:
                raise RuntimeError("Cube not solved")
            self.solved = True
            return
        self.face, angle = self.plan[self.index]
        self.normal = NORMAL[self.face]
        self.turning = rotation(quat).apply(self.normal)[2] > np.cos(0.4)
        self.phase = TURN if self.turning else FLIP
        self.goal_state = turn(pose, self.face, angle) if self.turning else pose
        if not self.turning:
            choices = FRAMES[rotation(FRAMES).apply(self.normal)[:, 2] > 0.999]
            self.goal = rotation(choices[np.abs(choices @ quat).argmax()])

    def _error(self, quat):
        if not self.turning:
            return self.goal * rotation(quat).inv()
        # During a layer turn only tilt matters, leaving yaw unconstrained.
        x, y, z = rotation(quat).apply(self.normal)
        tilt = [y, -x, 0, 1 + z]
        return Rotation.from_quat(tilt if np.linalg.norm(tilt) > 1e-6 else [1, 0, 0, 0])

    def features(self, quat, state):
        angles = state[:6]
        return np.concatenate(
            [
                rotation(quat).as_matrix()[:, :2].ravel(),
                self._error(quat).as_matrix()[:, :2].ravel(),
                np.sin(angles),
                np.cos(angles),
                wrap_angles(self.goal_state[:6] - angles) / np.pi,
                np.eye(2)[self.phase],
                np.eye(6)[self.face],
            ]
        )

    def stalled(self, state, quat, patience):
        """Watch the active hinge during a turn and the core during a flip."""
        if self.steps == 0:
            return False
        self.idle += 1
        if self.turning:
            if abs(wrap_angles(state[self.face] - self.reference[self.face])) > 0.4:
                self.reference = state[:6].copy()
                self.idle = 0
        elif abs(self.orientation @ quat) < 0.965:  # about 30 degrees, q and -q agree
            self.orientation = quat.copy()
            self.idle = 0
        # Repeated back-and-forth motion can also leave the same goal pending.
        if self.idle < patience and self.steps <= 2 * patience:
            return False
        self.idle = self.steps = 0
        self._replan_if_aligned(state, quat)
        return True

    def _replan_if_aligned(self, state, quat):
        # Don't round through a partial turn. Keep its original goal until seated.
        try:
            to_facelets(state, 0.22)
        except ValueError:
            return
        self._goal(state, quat, replan=True)

    def update(self, state, quat):
        self.steps += 1
        tilt = self._error(quat).magnitude()
        faces = np.linalg.norm(wrap_angles(self.goal_state[:6] - state[:6]))
        dots = (self.goal_state[6:] * state[6:]).reshape(20, 4).sum(1)
        worst = 2 * np.arccos(min(1.0, np.abs(dots).min()))
        self.held = self.held + 1 if tilt < 0.4 and max(faces, worst) < 0.2 else 0
        if self.held >= 3:
            if self.turning:
                self.index += 1
                self.turn_count += 1
            else:
                self.flip_count += 1
            self._goal(state, quat)
        elif (self.turning and self.steps >= 35 and faces > 1.8) or (
            not self.turning and self.steps >= 20 and tilt < 0.4 and worst > 1.0
        ):
            self._replan_if_aligned(state, quat)
