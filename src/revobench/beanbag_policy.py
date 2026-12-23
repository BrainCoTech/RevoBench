"""Camera and tactile inference for all three beanbag actions."""

from collections import deque
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

CHECKPOINT = Path(__file__).with_name("policies") / "beanbag_toss" / "student.npz"
INPUTS = ("observation.images.head", "normal_N")


def image_features(image):
    """Chroma moments in the head image. No color ID or world-space conversion."""
    if image.shape != (192, 256, 3) or image.dtype != np.uint8:
        raise ValueError("Expected the 256 x 192 head RGB image")
    r, g, b = image.transpose(2, 0, 1)
    chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    y, x = np.nonzero(chroma > 25)
    if not len(x):
        return np.zeros(5)
    h, w = chroma.shape
    weight = chroma[y, x].astype(float)
    weight /= weight.sum()
    u, v = (x + 0.5) / w, (y + 0.5) / h
    cx, cy = weight @ u, weight @ v
    return np.array(
        [
            cx,
            cy,
            np.sqrt(weight @ (u - cx) ** 2),
            np.sqrt(weight @ (v - cy) ** 2),
            np.sqrt(len(x) / (h * w)),
        ]
    )


class Memory:
    """Causal sensor history and the student's own outputs. No joint feedback or clock."""

    def __init__(self, vision, touch, feedback):
        self.history = deque(maxlen=49)
        self.scale = vision, touch, feedback
        self.visible = np.zeros(5)
        self.last = np.zeros(56)
        self.filtered = np.zeros(56)

    def encode(self, rgb, loads):
        v, t, a = self.scale
        if rgb[-1] > 0.03:
            self.visible = rgb
        self.filtered = 0.80 * self.filtered + 0.20 * self.last
        z = np.concatenate(
            (self.filtered, a * self.last, v * self.visible, t * np.tanh(loads.ravel()))
        )
        self.history.appendleft(z)
        return np.concatenate(
            [
                self.history[min(i, len(self.history) - 1)] * w
                for i, w in ((0, 1.0), (8, 0.65), (21, 0.55), (35, 0.65), (48, 0.45))
            ]
        ).astype(np.float32)


class BeanbagPolicy:
    """One frozen 56-output model, also used across pauses between button presses."""

    def __init__(self, path=CHECKPOINT):
        with np.load(path, allow_pickle=False) as f:
            self.actor_condition = str(f["actor_condition"])
            if self.actor_condition != "G0V0T1" or tuple(f["fields"]) != INPUTS:
                raise ValueError("Expected camera and touch only")
            self.memory = Memory(*f["scales"])
            self.mean = f["mean"]
            self.project = f["project"]
            self.centers = cKDTree(f["keys"])
            self.weights = f["targets"]
            self.k = int(f["neighbors"])
        if self.weights.shape != (self.centers.n, 56) or not 1 < self.k <= self.centers.n:
            raise ValueError("Invalid beanbag policy")

    def act(self, image, loads):
        if loads.shape != (2, 6) or not np.isfinite(loads).all():
            raise ValueError("Expected 12 normal loads")
        z = self.memory.encode(image_features(image), loads)
        d, i = self.centers.query((z - self.mean) @ self.project, k=self.k)
        w = (d * d + (0.12 * d[-1] + 1e-8) ** 2) ** -2
        target = ((w / w.sum()) @ self.weights[i]).astype(np.float32)
        self.memory.last = target.copy()
        return target
