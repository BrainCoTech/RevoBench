"""Audit a shared grasp from measured PhysX poses and contact reports."""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .safety import RIGID_MM, require, verify_hand_posture, verify_motion

TASK = "proposal_38_two_bottles_one_grasp"
MODELS = Path(__file__).parents[1] / "models"
BODIES = ("perfume", "oil", "plate")
DIGITS = ("thumb", "index", "middle", "ring", "little")
MASSES = (0.056, 0.048, 0.380)
YAW = -10.0
BASIS = Rotation.from_euler("z", YAW, degrees=True).as_matrix()
ORIGIN = np.array([0.255, 0.47, 0.8225])
GOAL = -232
HZ = 480
SUBSTEPS = 8
REST = 2 * HZ
START = np.array([[0, -12.1, 0.2], [0, 19.8, 0.2], [GOAL, 0, 0.2]])
FRICTION = ((0.95, 0.85), (0.95, 0.85), (0.55, 0.45))


@lru_cache
def geometry():
    """Projections and radial extrema occur at vertices of the scan's convex hull."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / f"{TASK}.usdc"))
    bottles = []
    for name in BODIES[:2]:
        mesh = stage.GetPrimAtPath(f"/World/Objects/{name}/scan")
        vertices = np.asarray(mesh.GetAttribute("points").Get(), float) * 1000
        bottles.append(vertices[ConvexHull(vertices).vertices])
    return bottles


@lru_cache
def reporting_names():
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    return frozenset(
        p.GetName()
        for p in stage.GetPrimAtPath("/revotron_bimanual").GetChildren()
        if p.GetAttribute("physxContactReport:threshold").Get() == 0
    )


def transit(pos, rot):
    """Use the lowest actual vertex of each bottle, not its centre of mass."""
    require(np.linalg.norm(pos[0] - START, axis=1).max() < 1, "Unexpected start")
    require(np.linalg.norm(pos[:, 2] - START[2], axis=1).max() < 3, "Plate moved")
    require(np.max(np.linalg.norm(np.diff(pos, axis=0), axis=2)) < 2, "Discontinuous motion")
    tilt = np.degrees(np.arccos(rot[:, :, 2, 2].clip(-1, 1)))
    require(tilt.max() <= 10, "Bottle or plate tipped")
    require(np.linalg.norm(np.diff(rot, axis=0), axis=(2, 3)).max() < 0.05, "Rotation jump")
    height = np.empty((len(pos), 2))
    rest = slice(-REST, None)
    drift, radius = [], []
    for i, vertices in enumerate(geometry()):
        for start in range(0, len(pos), 256):
            span = slice(start, start + 256)
            low = (rot[span, i, 2] @ vertices.T).min(1)
            height[span, i] = low + pos[span, i, 2]
        points = vertices @ rot[rest, i].transpose(0, 2, 1) + pos[rest, i, None]
        motion = np.max(np.linalg.norm(points - points[-1], axis=2))
        drift.append(float(motion))
        require(motion < 0.5, "Bottles must settle for two seconds")
        local = (points - pos[rest, 2, None]) @ rot[rest, 2]
        extent = np.linalg.norm(local[:, :, :2], axis=2).max()
        radius.append(float(extent))
        # The flat well ends around 70 mm, well inside the 120 mm lip.
        require(
            extent <= 69 and np.all((height[rest, i] >= 1) & (height[rest, i] <= 5)),
            "Bottle outside plate well",
        )
    require(height.min() >= -RIGID_MM, "Bottle below table")
    # Both feet clear the tallest point of the plate before horizontal transport.
    for floor in height.T:
        lifted = np.flatnonzero(floor > 6)
        require(len(lifted) and np.all(np.diff(lifted) == 1), "Discontinuous lift or regrasp")
    shared = np.flatnonzero(height.min(1) >= 30)
    require(len(shared) and np.all(np.diff(shared) == 1), "Missing continuous 30 mm shared lift")
    first, last = shared[0], shared[-1]
    require(height.min(1).max() >= 45, "Insufficient shared lift")
    distance = np.linalg.norm(pos[last, :2, :2] - pos[first, :2, :2], axis=1)
    require(distance.min() >= 200, "Shared carry under 200 mm")
    require(
        np.linalg.norm(pos[first, :2, :2] - START[:2, :2], axis=1).max() < 10
        and np.linalg.norm(pos[last, :2, :2] - pos[last, 2, :2], axis=1).max() < 38,
        "Lift at the start and lower over the plate",
    )
    return height, {
        "carry_steps": [int(first + 1), int(last + 1)],
        "distance_mm": distance.tolist(),
        "peak_clearance_mm": height.max(0).tolist(),
        "shared_peak_mm": float(height.min(1).max()),
        "max_tilt_deg": tilt[:, :2].max(0).tolist(),
        "settled_tilt_deg": tilt[rest, :2].max(0).tolist(),
        "settled_drift_mm": drift,
        "outer_radius_mm": radius,
    }


def grasp(contacts, links, names, pos, height):
    n = len(pos)
    robot = set(names)
    pads = [f"right_{d}_DIP_Link" for d in DIGITS]
    pairs = defaultdict(float)
    forces = np.zeros((n, 2, 5))
    touching = np.zeros(n, bool)
    desk = np.zeros((n, 3))
    support = np.zeros((n, 2))
    squeeze = np.zeros(n)
    for step, a, b, kind, force, depth, x, y, z, nx, ny, nz in contacts:
        require(
            1 <= step <= n
            and np.isfinite([force, depth, x, y, z, nx, ny, nz]).all()
            and force >= 0
            and abs(nx * nx + ny * ny + nz * nz - 1) < 0.001,
            "Invalid contact",
        )
        t = step - 1
        pairs[a, b, kind] = max(pairs[a, b, kind], depth)
        if a in robot or b in robot:
            link, body = (a, b) if a in robot else (b, a)
            require(link in pads and body in BODIES[:2], "Only right fingertips may touch bottles")
            touching[t] = True
            if kind == "soft":
                # PhysX normals point from actor 1 into actor 0. Count the
                # opposing walls only, never a fingertip under the sole.
                i = BODIES.index(body)
                sign = (-1 if i == 0 else 1) * (1 if link == a else -1)
                across = sign * (nx * BASIS[0, 1] + ny * BASIS[1, 1])
                h = (z - ORIGIN[2]) * 1000 - pos[t, i, 2]
                if across > 0.7 and 5 < h < 42:
                    forces[t, i, pads.index(link)] += force
        elif "desk" in (a, b):
            desk[t, BODIES.index(b if a == "desk" else a)] += force * abs(nz)
        elif "plate" in (a, b):
            i = BODIES.index(b if a == "plate" else a)
            # A rim strike or side contact cannot count as support under the base.
            h = (z - ORIGIN[2]) * 1000
            up = -nz if a == "plate" else nz
            if up > 0.9 and abs(h - height[t, i]) < 2 and 0 < h < 6:
                support[t, i] += force * up
        else:
            require({a, b} == set(BODIES[:2]), "Unexpected contact pair")
            squeeze[t] += force

    elbow = links[:, [names.index("Link4_L"), names.index("Link4_R")], 2].max()
    safety = verify_motion(elbow, pairs, robot)
    require(np.all(desk[HZ // 4 : HZ // 2, :2].mean(0) > 0.3), "Missing initial table support")
    require(np.all(support[-REST:] > 0.05), "Missing continuous plate support")
    require(np.all(desk[-REST:, 2] > 0.1), "Unsupported plate")
    require(not touching[-REST:].any(), "Hand did not release")
    # Measure take-off and landing independently of labels. Include the interval
    # from the first bottle leaving the desk until both have made plate contact.
    takeoff = np.array([np.flatnonzero(f > 0.005)[-1] + 1 for f in desk[:, :2].T])
    landing = np.array([np.flatnonzero(f > 0.005)[0] for f in support.T])
    high = np.flatnonzero(height.min(1) >= 30)
    require(takeoff.max() <= high[0] and landing.min() > high[-1], "Interrupted transport")
    require(np.ptp(takeoff) <= HZ / 10 and np.ptp(landing) <= HZ / 10, "Separate lifts or landings")
    held = (np.arange(n) >= takeoff.min()) & (np.arange(n) < landing.max())
    require(not desk[high, :2].any() and not support[high].any(), "Support during carry")
    require(np.all(squeeze[held] > 0.005), "Pair separated")
    active = forces[held] > 0.005
    require(
        active[:, 0, 0].all() and np.all(active[:, 1, 1:].sum(1) >= 2),
        "Lost opposing right-hand contact with one or both bottles",
    )
    palm = links[:, names.index("right_hand_base_link")]
    left = links[:, names.index("left_hand_base_link")]
    require(np.linalg.norm(left[:, :3] - left[0, :3], axis=1).max() < 0.005, "Left hand moved")
    require(
        np.linalg.norm(palm[-REST:, :3] - palm[0, :3], axis=1).max() < 0.005,
        "Withdraw before two-second rest",
    )
    verify_hand_posture(palm[:, 3:], "right")
    posture = verify_hand_posture(
        palm[:, 3:],
        "right",
        held,
        min_down=0.8,
        tool_axes=np.broadcast_to(-BASIS[:, 0], (n, 3)),
        min_web_cos=0.9,
    )
    return {
        "lift_steps": [int(takeoff.min() + 1), int(landing.max())],
        "takeoff_steps": (takeoff + 1).tolist(),
        "landing_steps": (landing + 1).tolist(),
        "min_pad_count": int(active.any(1).sum(1).min()),
        "min_pad_load_N": forces[held].sum(1).min(0).tolist(),
        "plate_support_N": support[-REST:].mean(0).tolist(),
        "rest_seconds": REST / HZ,
        "posture": posture,
        "safety": safety,
    }


def verify(*, poses, links, names, contacts, masses, materials, plan_ticks, steps):
    require(
        steps == plan_ticks * SUBSTEPS
        and steps > HZ + REST
        and len(names) == 66
        and set(names) == reporting_names(),
        "Incomplete 480 Hz trace",
    )
    poses, links = np.asarray(poses, float), np.asarray(links, float)
    for arr, count in ((poses, 3), (links, 66)):
        require(
            arr.shape == (steps, count, 7)
            and np.isfinite(arr).all()
            and np.allclose(np.linalg.norm(arr[:, :, 3:], axis=2), 1, atol=1e-5),
            "Invalid pose samples",
        )
    require(np.allclose(masses, MASSES), "Unexpected masses")
    for actual, expected in zip(materials, FRICTION, strict=True):
        require(
            np.shape(actual) == (1, 3) and np.allclose(actual, [[*expected, 0]]),
            "Unexpected friction or restitution",
        )
    pos = (poses[:, :, :3] - ORIGIN) @ BASIS * 1000
    rot = BASIS.T @ Rotation.from_quat(poses[:, :, 3:].reshape(-1, 4)).as_matrix().reshape(
        steps, 3, 3, 3
    )
    height, result = transit(pos, rot)
    return {**result, **grasp(contacts, links, names, pos, height)}


def verify_mt(samples, regions, result, ticks):
    """Audit raw live MT observations at 60 Hz, including the lift and the descent."""
    require(
        len(samples) == ticks
        and all(
            row["tick"] == i
            and row["step"] == i * SUBSTEPS
            and 0 <= row["matrix_error"] < 2e-6
            and 0 <= row["surface_error_mm"] < 0.001
            for i, row in enumerate(samples, 1)
        ),
        "Viewport and MT out of sync",
    )
    targets = ["/World/Objects/" + name for name in BODIES[:2]]
    for side in ("left", "right"):
        require(all(row[side]["targets"] == targets for row in samples), "Wrong MT targets")
        depth = np.array([row[side]["depth_mm"] for row in samples])
        pressure = np.array([row[side]["pressure"] for row in samples])
        require(
            depth.shape == (ticks, 5)
            and pressure.shape == (ticks, 451)
            and np.isfinite(depth).all()
            and np.isfinite(pressure).all()
            and np.all(depth >= 0)
            and np.all(pressure >= 0),
            "Invalid MT observations",
        )
        if side == "left":
            require(not depth.any() and not pressure.any(), "Left MT contact")

    labels = np.asarray(regions["right"])
    peaks = []
    for digit in DIGITS:
        mask = labels == digit + "_tip"
        require(mask.shape == (451,) and mask.any(), "Missing fingertip pressure region")
        peaks.append(pressure[:, mask].max(1))
    tip = np.column_stack(peaks)
    start, end = result["lift_steps"]
    require(1 <= start < end <= ticks * SUBSTEPS, "Invalid lift window")
    # Include the two control samples bracketing the full airborne interval.
    first, last = max(1, start // SUBSTEPS), (end + SUBSTEPS - 1) // SUBSTEPS
    held = slice(first - 1, last)
    live = (depth[held] > 0.15) & (tip[held] > 0)
    require(live[:, 0].all() and np.all(live.sum(1) >= 3), "Lost multi-finger MT contact")
    require(not depth[-1].any() and not pressure[-1].any(), "MT still active at rest")
    return {
        "grip_ticks": [first, last],
        "min_digits": int(live.sum(1).min()),
        "min_depth_mm": depth[held].min(0).tolist(),
        "min_tip_pressure": tip[held].min(0).tolist(),
        "peak_depth_mm": depth.max(0).tolist(),
        "max_matrix_error": max(row["matrix_error"] for row in samples),
        "max_surface_error_mm": max(row["surface_error_mm"] for row in samples),
    }
