"""One student with three entry points. Only resets and completion use scene state."""

import numpy as np

from .beanbag_policy import BeanbagPolicy
from .beanbag_sim import HANDS, BeanbagSim

THROWS = {"left_to_right": "left", "right_to_left": "right"}


def _held(rows, side, duration):
    """Check sustained, exclusive support and low final speed relative to the palm."""
    if len(rows) < duration:
        return False
    window = rows[-duration:]
    loaded = (window[:, 5 + side] > 0) & (window[:, 3 + side] > 0.05)
    local = window[:, 9 + 3 * side : 12 + 3 * side]
    return bool(
        loaded[-1]
        and loaded.mean() >= 0.8
        and not window[:, 6 - side].any()
        and np.linalg.norm(local[-1] - local[-5]) * 120 < 0.35
    )


def _caught(rows, source):
    hand = rows[:, 5:7].astype(bool)
    edges = np.diff(np.r_[False, ~hand.any(axis=1), False].astype(int))
    for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if a == 0 or b - a < 48:
            continue
        if b == len(rows):
            return False
        dest = 1 - source
        prior = rows[max(0, a - 48) : a]
        flight = rows[a:b]
        if (
            len(prior) < 48
            or prior[:, 5 + dest].any()
            or (prior[:, 3 + source] > 0.05).mean() < 0.8
            or prior[-1, 3 + source] <= 0.05
            or flight[:, 2].max() - rows[a, 2] < 0.045
            or (1 - 2 * source) * (rows[a, 0] - rows[b, 0]) < 0.14
            or not hand[b, dest]
            or hand[b, source]
        ):
            raise RuntimeError("Invalid throw or missed catch")
        # Allow the initial rebound, then wait for the fingers to enclose the bag.
        if len(rows) - b < 240:
            return False
        if not any(
            not hand[b:k, source].any() and _held(rows[:k], dest, 72)
            for k in range(b + 72, b + 121)
        ):
            raise RuntimeError("Unstable catch")
        return _held(rows, dest, 144)
    return False


def _picked_up(rows, side):
    # The bag must leave the desk and settle after the wrist has turned palm up.
    if len(rows) < 192 or not rows[:, 7].any() or rows[-192:, 7].any():
        return False
    return (
        _held(rows, side, 192)
        and rows[-96:, 2].min() > 0.99
        and np.ptp(rows[-80:, :3], axis=0).max() < 0.004
        and rows[-80:, 3 + side].max() < 2.0
    )


class Beanbag:
    """Advance a single closed-loop session at 60 Hz, pausing on a verified hold."""

    def __init__(self, stage, edits, skill, pickup_hand="right"):
        if skill not in (*THROWS, "pickup") or pickup_hand not in HANDS:
            raise ValueError("Unknown beanbag skill or hand")
        self.policy = BeanbagPolicy()
        self.sim = BeanbagSim()
        self.side = THROWS.get(skill, pickup_hand)
        if skill == "pickup":
            self.sim.reset("table", (0.04 if pickup_hand == "right" else -0.04, 0.54))
        elif self.side == "left":
            self.sim.reset("left")
        self.display = None
        if stage is not None:
            from .beanbag_display import BeanbagDisplay

            self.display = BeanbagDisplay(stage, edits, self.sim.model)
        self.tick = 0
        self._begin(skill)
        self.show()

    def _begin(self, skill):
        self.skill = skill
        self.complete = False
        self._substeps = 0
        self._rows = np.empty((8 * (360 if skill == "pickup" else 180), 15))

    def resume(self, skill):
        if not self.complete or THROWS.get(skill) != self.side:
            raise ValueError("Throw from the holding hand or reset")
        self._begin(skill)

    def step(self):
        if self.complete:
            return True
        self.image, self.loads = self.sim.observe()
        self.action = self.policy.act(self.image, self.loads)
        self.trace = self.sim.step(self.action)
        self.tick += 1
        self.show()
        self._rows[self._substeps : self._substeps + 8] = self.trace
        self._substeps += 8
        if self.trace[:, 8].any() or self.sim.surface[:, 2].any():
            raise RuntimeError("Unexpected robot contact")
        rows = self._rows[: self._substeps]
        side = HANDS.index(self.side)
        if self.skill == "pickup":
            self.complete = _picked_up(rows, side)
        else:
            if self.trace[:, 7].any():
                raise RuntimeError("Dropped beanbag")
            self.complete = _caught(rows, side)
            if self.complete:
                self.side = HANDS[1 - side]
        if not self.complete and self._substeps == len(self._rows):
            raise RuntimeError("Beanbag skill timed out")
        return self.complete

    def show(self):
        if self.display:
            self.display.show(self.sim.data)

    def close(self):
        self.sim.close()
