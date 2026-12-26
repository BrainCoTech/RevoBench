"""Dimensions and acceptance checks for the four-piece packing tray, in mm."""

from itertools import combinations, product

import numpy as np
from scipy.spatial.transform import Rotation

from .safety import RIGID_MM, require, verify_hand_posture, verify_motion

TASK = "proposal_24_pack_tetris"
ORIGIN = np.array([0, 0.50, 0.8225])
RATE = 480
HOLD = 2 * RATE + 1
PITCH, WIDTH, HEIGHT = 37.8, 35.0, 25.5
HALF = (136, 130)
BASE = 6.0
# Coordinates are relative to the middle of the long rail of each piece.
CELLS = {
    "zig": ((-1, 0), (0, 0), (0, -1), (1, -1)),
    "tee": ((-1, 0), (0, 0), (1, 0), (0, -1)),
    "ell": ((-1, 0), (0, 0), (1, 0), (-1, -1)),
    "bar": ((-1.5, 0), (-0.5, 0), (0.5, 0), (1.5, 0)),
}
TARGET = {"zig": (2, 2), "tee": (-2, 2), "ell": (2, -1), "bar": (-1.5, -2)}
START = {
    "zig": (234, 82, 22),
    "tee": (-236, 88, -19),
    "ell": (235, -63, 25),
    "bar": (-245, -85, -23),
}
BODIES = ("frame", *CELLS)
MASSES = {"frame": 0.46, "zig": 0.050, "tee": 0.050, "ell": 0.050, "bar": 0.050}
HANDS = {"zig": "right", "tee": "left", "ell": "right", "bar": "left"}
SIDES = ("left", "right")
DIGITS = ("thumb", "index", "middle", "ring", "little")


def blanks(name):
    """The continuous pieces include the narrow bridges between their cells."""
    p, w = PITCH, WIDTH
    if name == "zig":
        return [
            (-p / 2, (w - p) / 4, w + p, (w + p) / 2),
            (p / 2, (p - w) / 4 - p, w + p, (w + p) / 2),
        ]
    if name == "bar":
        return [(0, 0, w + 3 * p, w)]
    return [(0, 0, w + 2 * p, w), (-p if name == "ell" else 0, -(w + p) / 2, w, p)]


def corners(name):
    """Conservative rectangular envelopes, including all bridges and bevels."""
    return np.array(
        [
            (x + sx * w / 2, y + sy * d / 2, z)
            for x, y, w, d in blanks(name)
            for sx, sy, z in product((-1, 1), (-1, 1), (0, HEIGHT))
        ]
    )


def placement(name, pos, rot):
    """Measure every pose in the moving tray's coordinate system."""
    goal = np.r_[PITCH * np.array(TARGET[name]), BASE]
    error = np.linalg.norm(pos - goal, axis=1)
    yaw = np.abs(np.degrees(np.arctan2(rot[:, 1, 0], rot[:, 0, 0])))
    require(np.all(error <= 3.0), f"{name} translation exceeds 3 mm")
    require(np.all(yaw <= 5.0), f"{name} yaw exceeds 5 degrees")
    require(np.all(rot[:, 2, 2] > np.cos(np.deg2rad(1))), f"Tilted {name}")
    pts = corners(name) @ rot.transpose(0, 2, 1) + pos[:, None]
    require(np.all(abs(pts[:, :, :2]) < HALF), f"{name} outside inner walls")
    require(np.all(abs(pts[:, ::2, 2] - BASE) <= RIGID_MM), f"{name} off the floor")
    # Check the four nominal cells independently of the solid blanks.
    centers = np.column_stack((np.array(CELLS[name]) * PITCH, np.zeros(4)))
    xy = pos[:, None, :2] + centers @ rot.transpose(0, 2, 1)[:, :, :2]
    half = WIDTH / 2 * abs(rot[:, :2, :2]).sum(axis=2)
    require(np.all(abs(xy) + half[:, None] < HALF), f"{name} cell out of bounds")
    return {
        "error_mm": float(error[-1]),
        "yaw_deg": float(yaw[-1]),
        "max_cell_error_mm": float(np.linalg.norm(xy[-1] - (goal + centers)[:, :2], axis=1).max()),
        "wall_clearance_mm": float((HALF - abs(pts[:, :, :2])).min()),
    }


def separation(pos, rot):
    """Require a separating plane for every pair of blank envelopes at every step."""
    boxes = {}
    for i, name in enumerate(CELLS, 1):
        world = corners(name) @ rot[:, i].transpose(0, 2, 1) + pos[:, i, None]
        boxes[name] = world.reshape(len(world), -1, 8, 3)
    closest = np.inf
    for a, b in combinations(CELLS, 2):
        for left in boxes[a].transpose(1, 0, 2, 3):
            for right in boxes[b].transpose(1, 0, 2, 3):
                # This layout always has clearance along a tray axis, including
                # during transport. Using the full blanks also covers the seams.
                gap = np.maximum(left.min(1) - right.max(1), right.min(1) - left.max(1))
                margin = gap.max(1).min()
                require(margin > 0, f"Overlapping or touching pieces: {a} / {b}")
                closest = min(closest, margin)
    return float(closest)


def contacts(data, count, links):
    """Resolve reports into normal loads, retaining the signed support direction."""
    events = np.asarray(data["contacts"])
    pairs = np.asarray(data["pairs"])
    require(
        events.ndim == 2
        and events.shape[1] == 10
        and np.isfinite(events).all()
        and np.all(events[:, :2] == np.floor(events[:, :2]))
        and np.all((events[:, 0] >= 1) & (events[:, 0] <= count))
        and np.array_equal(np.unique(events[:, 1]), np.arange(len(pairs)))
        and np.all(events[:, 2] >= 0)
        and np.allclose(np.linalg.norm(events[:, 4:7], axis=1), 1, atol=1e-4),
        "Invalid PhysX reports",
    )
    depth = {}
    pads = np.zeros((count, 4, 5))
    desk = np.zeros((count, 5))
    floor = np.zeros((count, 4))
    touch = np.zeros((count, 4), bool)
    for i, (a, b, kind, part) in enumerate(pairs):
        rows = events[events[:, 1] == i]
        step = rows[:, 0].astype(int) - 1
        force = rows[:, 2]
        vertical = force * rows[:, 6]
        key = (a, b, kind)
        depth[key] = max(depth.get(key, 0), float(rows[:, 3].max()))
        if b in links or a == "desk" or (a == "frame" and b in CELLS):
            a, b, vertical = b, a, -vertical
        if a in links:
            require(b in CELLS and a.startswith(HANDS[b] + "_"), f"Unexpected contact: {a} / {b}")
            j = BODIES.index(b) - 1
            touch[step, j] = True
            if kind == "soft":
                digit = a.split("_")[1]
                require(digit in DIGITS and a.endswith("_DIP_Link"), "Non-tip grip")
                np.add.at(pads[:, j, DIGITS.index(digit)], step, force)
        elif a in BODIES and b == "desk":
            np.add.at(desk[:, BODIES.index(a)], step, vertical)
        elif a in CELLS and b == "frame":
            require(part == "floor" and kind == "rigid", f"{a} wedged against rim")
            np.add.at(floor[:, BODIES.index(a) - 1], step, vertical)
        else:
            raise RuntimeError(f"Piece collision or unexpected contact: {a} / {b}")
    return depth, pads, desk, floor, touch


def carry(name, pos, rot, pads, desk, floor):
    """Audit the entire interval without desk or tray support at 480 Hz."""
    on_table = np.flatnonzero(desk > 0)
    on_floor = np.flatnonzero(floor > 0)
    require(len(on_table) and len(on_floor), f"No support evidence for {name}")
    first, end = int(on_table[-1] + 1), int(on_floor[0])
    require(end > first, f"No unsupported interval for {name}")
    window = slice(first, end)
    low = pos[window, 2] + (corners(name) @ rot[window, 2, :].T).min(0)
    require(low.max() >= 50, f"{name} was not lifted clear of the table")
    loaded = pads[window] > 0.005
    require(np.all(loaded[:, 0]) and np.all(loaded.sum(1) >= 3), f"Lost grip on {name}")
    require(loaded.any(0).all(), f"Missing digit on {name}")
    yaw = np.unwrap(np.arctan2(rot[window, 1, 0], rot[window, 0, 0]))
    turn = abs(float(np.rad2deg(yaw[-1] - yaw[0])))
    require(turn >= 12, f"Missing in-hand rotation of {name}")
    return {
        "first_air_step": first + 1,
        "last_air_step": end,
        "lift_mm": float(low.max()),
        "turn_deg": turn,
        "min_loaded_digits": int(loaded.sum(1).min()),
        "min_pad_loads_N": pads[window].min(0).tolist(),
    }


def settle(pos, rot, hands, support, touch):
    """Include both endpoints of a two-second, released, arm-clear interval."""
    require(
        len(pos) >= HOLD and np.all(support[-HOLD:] > 0) and not touch[-HOLD:].any(),
        "Missing 2 s of released floor support",
    )
    require(
        np.all(hands[-HOLD:, :, 2] > 1.04) and np.all(np.abs(hands[-HOLD:, :, 0]) > 0.32),
        "Arms not withdrawn",
    )
    drift = np.linalg.norm(pos[-HOLD:] - pos[-1], axis=2)
    change = rot[-HOLD:] @ rot[-1].transpose(0, 2, 1)
    angle = Rotation.from_matrix(change.reshape(-1, 3, 3)).magnitude()
    require(drift.max() <= 0.5 and angle.max() <= np.deg2rad(0.5), "Unstable landing")
    return {
        "hold_s": (HOLD - 1) / RATE,
        "drift_mm": float(drift.max()),
        "drift_deg": float(np.degrees(angle.max())),
    }


def verify(data):
    """Replay the same substep evidence in the Viewer and in the offline check."""
    count = len(data["steps"])
    links = frozenset(data["robot_links"])
    require(
        data["task"] == TASK
        and tuple(data["body_order"]) == BODIES
        and data["rate_hz"] == RATE
        and count == data["ticks"] * 8 == data["plan_ticks"] * 8
        and count > HOLD
        and np.array_equal(data["steps"], np.arange(1, count + 1)),
        "Incomplete physics history",
    )
    require(
        len(links) == 66
        and np.allclose(data["masses_kg"], [MASSES[b] for b in BODIES])
        and np.allclose(data["materials"], [[0.34, 0.29, 0], *[[0.95, 0.9, 0]] * 4]),
        "Bad reporting, mass or material",
    )
    bodies = np.asarray(data["poses_m_xyzw"], float)
    hands = np.asarray(data["hands_m_xyzw"], float)
    elbows = np.asarray(data["elbow_m"], float)
    require(
        bodies.shape == (count, 5, 7)
        and hands.shape == (count, 2, 7)
        and elbows.shape == (count, 2)
        and np.isfinite(bodies).all()
        and np.isfinite(hands).all()
        and np.isfinite(elbows).all()
        and np.allclose(np.linalg.norm(bodies[:, :, 3:], axis=2), 1, atol=1e-5),
        "Missing measured transforms",
    )
    pos = (bodies[:, :, :3] - ORIGIN) * 1000
    rot = Rotation.from_quat(bodies[:, :, 3:].reshape(-1, 4)).as_matrix().reshape(count, 5, 3, 3)
    inverse = rot[:, :1].swapaxes(-1, -2)
    local = (inverse @ (pos - pos[:, :1])[..., None])[..., 0]
    orientation = inverse @ rot
    depth, pads, desk, floor, touch = contacts(data, count, links)
    safety = verify_motion(float(elbows.max()), depth, links)
    require(np.all(desk[96:192] > 0) and not touch[:192].any(), "Missing settled start")
    require(np.all(desk[-HOLD:, 0] > 0), "Tray not supported")
    steady = settle(pos, rot, hands, floor, touch)
    clearance = separation(local, orientation)
    posture = {}
    for j, side in enumerate(SIDES):
        q = hands[:, j, 3:]
        verify_hand_posture(q, side)
        active = touch[:, [HANDS[b] == side for b in CELLS]].any(1)
        posture[side] = verify_hand_posture(q, side, active, min_down=0.75, min_inward=None)
    results = {}
    previous = 0
    for j, name in enumerate(CELLS):
        i = j + 1
        start = START[name]
        require(np.linalg.norm(pos[191, i] - [*start[:2], 0]) < 1, "Invalid start for " + name)
        flight = carry(name, pos[:, i], rot[:, i], pads[:, j], desk[:, i], floor[:, j])
        require(flight["first_air_step"] > previous, "Pieces carried out of sequence")
        previous = flight["last_air_step"]
        results[name] = {
            **flight,
            **placement(name, local[-HOLD:, i], orientation[-HOLD:, i]),
            "floor_min_N": float(floor[-HOLD:, j].min()),
        }
    return {
        "pieces": results,
        "posture": posture,
        "safety": safety,
        "separation_mm": clearance,
        **steady,
    }


def verify_mt(samples, regions, metrics, ticks):
    """Compare both live MT streams to the measured unsupported intervals."""
    require(len(samples) == ticks // 2 + 27, "Missing Viewer samples")
    times = np.asarray([s["tick"] for s in samples])
    require(
        all(
            s["frame"] == i
            and s["tick"] == min(ticks, 2 * max(0, i - 10))
            and 0 <= s["stage_error"] < 2e-6
            and 0 <= s["mesh_error_mm"] < 1e-3
            for i, s in enumerate(samples)
        ),
        "Viewer and MT frames not synchronized",
    )
    result = {}
    for side in SIDES:
        names = [n for n in CELLS if HANDS[n] == side]
        paths = ["/World/Objects/" + n for n in names]
        require(all(s[side]["targets"] == paths for s in samples), "Wrong tactile target")
        depth = np.asarray([s[side]["depth_mm"] for s in samples])
        channels = np.asarray([s[side]["pressure"] for s in samples])
        labels = np.asarray(regions[side])
        require(
            depth.shape == (len(times), 5)
            and channels.shape == (len(times), 451)
            and labels.shape == (451,)
            and np.isfinite(depth).all()
            and np.isfinite(channels).all()
            and (depth >= 0).all()
            and (channels >= 0).all(),
            "Invalid MT readings",
        )
        tips = []
        for digit in DIGITS:
            mask = labels == digit + "_tip"
            require(mask.any(), "Missing tip channels")
            tips.append(channels[:, mask].max(1))
        pressure = np.column_stack(tips)
        for name in names:
            pick = metrics["pieces"][name]
            active = (times * 8 >= pick["first_air_step"]) & (times * 8 <= pick["last_air_step"])
            live = (depth[active] > 0.15) & (pressure[active] > 0)
            require(
                active.any() and live[:, 0].all() and (live.sum(1) >= 3).all(),
                f"Missing multi-finger MT for {name}",
            )
            result[name] = {
                "side": side,
                "frames": int(active.sum()),
                "min_digits": int(live.sum(1).min()),
                "min_depth_mm": depth[active].min(0).tolist(),
                "min_tip_pressure": pressure[active].min(0).tolist(),
            }
    return result
