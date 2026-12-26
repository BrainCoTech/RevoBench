"""Independent 480 Hz verification of a horizontal three-can stack."""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .safety import RIGID_MM, require, verify_hand_posture, verify_motion

TASK = "proposal_75_can_pyramid"
MODELS = Path(__file__).parents[1] / "models"
BODIES = ("left_can", "right_can", "top_can")
DIGITS = ("thumb", "index", "middle", "ring", "little")
SIDES = ("left", "right")
HZ = 480
SUBSTEPS = 8
REST = 3 * HZ
# A light, partially filled can. All three share the same mass and friction.
MASS = 0.110
FRICTION = (0.95, 0.85, 0.0)
RADIUS = 33.8
TABLE = 822.5
START = np.array([[-190, 480], [160, 480], [293, 450]])


@lru_cache
def reporting_names():
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    return frozenset(
        p.GetName()
        for p in stage.GetPrimAtPath("/revotron_bimanual").GetChildren()
        if p.GetAttribute("physxContactReport:threshold").Get() == 0
    )


@lru_cache
def vertices():
    """Extreme displacements of any rigid scan occur at convex hull vertices."""
    from pxr import Usd
    from scipy.spatial import ConvexHull

    stage = Usd.Stage.Open(str(MODELS / f"{TASK}.usdc"))
    mesh = stage.GetPrimAtPath("/World/Objects/left_can/scan")
    points = np.asarray(mesh.GetAttribute("points").Get(), float) * 1000
    return points[ConvexHull(points).vertices]


def contact_history(contacts, names, steps, elbow):
    """Reconstruct compressive pad, desk and pair loads, indexed by PhysX step."""
    pairs = defaultdict(float)
    robot = set(names)
    actors = robot.union(BODIES, {"desk"})
    touch = np.zeros((steps, 3), bool)
    pads = np.zeros((steps, 3, 5))
    table = np.zeros((steps, 3))
    desk_contact = np.zeros((steps, 3), bool)
    support = np.zeros((steps, 2))
    fingers = {f"{s}_{d}_DIP_Link": (s, j) for s in SIDES for j, d in enumerate(DIGITS)}
    for step, a, b, kind, force, depth, x, y, z, nx, ny, nz in contacts:
        require(
            1 <= step <= steps
            and step == int(step)
            and a != b
            and a in actors
            and b in actors
            and kind in ("soft", "rigid")
            and 0 <= force < np.inf
            and -np.inf < depth < np.inf
            and abs(nx * nx + ny * ny + nz * nz - 1) < 0.001
            and np.isfinite(x + y + z),
            "Invalid contact report",
        )
        if force == 0 and depth <= 0:
            continue
        t = int(step) - 1
        pairs[a, b, kind] = max(pairs[a, b, kind], depth)
        if a not in BODIES and b not in BODIES:
            continue
        if b in BODIES and (a not in BODIES or b == BODIES[2]):
            a, b, nz = b, a, -nz
        i = BODIES.index(a)
        if b in robot:
            require(b in fingers, "Non-fingertip can contact")
            side, digit = fingers[b]
            require(side == ("left" if i == 0 else "right"), "Wrong hand on can")
            touch[t, i] = True
            if kind == "soft":
                pads[t, i, digit] += force
            continue
        require(kind == "rigid", "Invalid soft support")
        if b == "desk":
            desk_contact[t, i] = True
            table[t, i] += force
        elif i == 2:
            require(nz > 0, "Contact does not support the upper can")
            support[t, BODIES.index(b)] += force
    safety = verify_motion(elbow, pairs, robot)
    return touch, pads, table, desk_contact, support, safety


def check_saddle(pos, axes, support, table, desk_contact):
    """Both cap axes are unoriented. Test forces and geometry at every sample."""
    require(np.all(support > 0), "Lost two-sided compressive support")
    require(not desk_contact[:, 2].any(), "Upper can touched desk")
    require(np.all(table[:, :2] > 0), "Base lost desk support")
    dots = np.sum(axes[:, :2] * axes[:, 2:3], axis=2)
    angles = np.degrees(np.arccos(np.clip(np.abs(dots), 0, 1)))
    pitch = np.degrees(np.arcsin(np.clip(np.abs(axes[:, :, 2]), 0, 1)))
    # Fail closed at exactly ten degrees despite arccos rounding down.
    require(np.max(angles) < 10 - 1e-10, "Can axis mismatch")
    require(np.max(pitch) < 10 - 1e-10, "Can not horizontal")
    delta = pos[:, 2:3] - pos[:, :2]
    axial = np.sum(delta * axes[:, :2], axis=2)
    radial = np.linalg.norm(delta - axial[:, :, None] * axes[:, :2], axis=2)
    require(
        np.all(delta[:, 0, 0] > 0)
        and np.all(delta[:, 1, 0] < 0)
        and np.all(delta[:, :, 2] > RADIUS)
        and np.max(np.abs(axial)) < 20
        and np.max(np.abs(radial - 2 * RADIUS)) < 3,
        "Upper can outside saddle",
    )
    return {
        "support_min_n": support.min(0).tolist(),
        "support_mean_n": support.mean(0).tolist(),
        "upper_desk_contacts": int(desk_contact[:, 2].sum()),
        "angle_max_deg": angles.max(0).tolist(),
        "pitch_max_deg": pitch.max(0).tolist(),
        "base_spacing_mm": float(pos[-1, 1, 0] - pos[-1, 0, 0]),
    }


def carry_windows(pos, touch, pads, table, desk_contact, support):
    """Bound each transfer by the last and next measured load on a support."""
    windows = {}
    for i, name in enumerate(BODIES):
        peak = int(np.argmax(pos[:, i, 2]))
        supported = table[:, i] > 0
        if i == 2:
            supported |= (support > 0).any(1)
        before = np.flatnonzero(supported[:peak])
        after = np.flatnonzero(supported[peak:])
        require(len(before) and len(after), "Missing lift or landing for " + name)
        start, stop = int(before[-1]) + 1, int(after[0]) + peak
        air = slice(start, stop)
        active = pads[air, i] > 0
        # The unloading table manifold can still contain zero-impulse points
        # at takeoff. Require pad forces from the first unloaded step onward.
        clear = pos[air, i, 2] > RADIUS + RIGID_MM
        require(
            stop - start >= HZ // 2
            and pos[peak, i, 2] > RADIUS + 40
            and abs(pos[start, i, 0] - pos[stop, i, 0]) > 80
            and not desk_contact[air, i][clear].any()
            and active[:, 0].all()
            and np.all(active.sum(1) >= 3)
            and touch[stop:, i].any(),
            "Missing continuous opposing grasp or controlled landing for " + name,
        )
        if i == 2:
            release = int(np.flatnonzero(touch[:, i])[-1])
            require(not desk_contact[peak:, i].any(), "Upper can touched desk after lift")
            require(
                np.all(support[release:] > 0) and np.all(table[release:, :2] > 0),
                "Lost two-sided support after release",
            )
        windows[name] = [start + 1, stop]

    first_top = np.flatnonzero(touch[:, 2])[0]
    require(
        first_top >= HZ // 2
        and not touch[first_top:, :2].any()
        and (table[first_top - HZ // 2 : first_top, :2] > 0).all()
        and (table[first_top, 2] > 0)
        and not support[: windows[BODIES[2]][0] - 1].any(),
        "Must place and release both bases before grasping the upper can",
    )
    return windows


def verify(*, poses, links, names, contacts, masses, materials, plan_ticks, steps):
    poses, links = np.asarray(poses), np.asarray(links)
    require(
        steps == plan_ticks * SUBSTEPS
        and steps > REST
        and len(names) == 66
        and set(names) == reporting_names(),
        "Incomplete 480 Hz trace or robot links",
    )
    for arr, count in ((poses, 3), (links, 66)):
        require(
            arr.shape == (steps, count, 7)
            and np.isfinite(arr).all()
            and np.allclose(np.linalg.norm(arr[:, :, 3:], axis=2), 1, atol=1e-5),
            "Invalid pose data",
        )
    require(np.shape(masses) == (3,) and np.allclose(masses, MASS), "Unexpected can mass")
    require(
        np.shape(materials) == (3, 1, 3) and np.allclose(materials, FRICTION),
        "Unexpected can material",
    )
    pos = poses[:, :, :3].astype(float) * 1000 - [0, 0, TABLE]
    rot = Rotation.from_quat(poses[:, :, 3:].reshape(-1, 4)).as_matrix().reshape(steps, 3, 3, 3)
    axes = rot[:, :, :, 1]
    require(
        np.max(np.abs(pos[0, :, :2] - START)) < 1
        and np.max(np.abs(pos[0, :, 2] - RADIUS)) < RIGID_MM
        and np.max(np.linalg.norm(np.diff(pos, axis=0), axis=2)) < 2
        and np.max(np.linalg.norm(np.diff(rot, axis=0), axis=(2, 3))) < 0.05,
        "Unexpected start or discontinuous motion",
    )
    require(np.max(np.abs(axes[:, :, 2])) < np.sin(np.radians(10)) - 1e-12, "Can not horizontal")
    elbow = links[:, [names.index("Link4_L"), names.index("Link4_R")], 2].max()
    touch, pads, table, desk_contact, support, safety = contact_history(
        contacts, names, steps, elbow
    )
    windows = carry_windows(pos, touch, pads, table, desk_contact, support)

    # A three-second interval at 480 Hz includes both endpoint observations.
    end = slice(-REST - 1, None)
    require(not touch[end].any(), "Hand contact during free rest")
    final = check_saddle(pos[end], axes[end], support[end], table[end], desk_contact[end])
    posture = {}
    for side in SIDES:
        palm = links[:, names.index(side + "_hand_base_link")]
        verify_hand_posture(palm[:, 3:], side)
        active = touch[:, 0] if side == "left" else touch[:, 1:].any(1)
        # Thumb webs face the work area. Local -Y (left) and +Y (right)
        # should point toward the midline while the palms face down.
        inward = np.zeros((steps, 3))
        inward[:, 0] = 1 if side == "left" else -1
        posture[side] = verify_hand_posture(
            palm[:, 3:], side, active, tool_axes=inward, min_web_cos=0.75, min_down=0.8
        )
        hand_ids = [j for j, n in enumerate(names) if n.startswith(side + "_")]
        gap = links[end, hand_ids, None, :3] - poses[end, None, :, :3]
        distance = np.linalg.norm(gap, axis=3).min()
        require(distance > 0.20, "Hand not withdrawn for three seconds")
        posture[side]["min_clearance_m"] = float(distance)

    points = vertices()
    low = np.empty((steps, 3))
    for k in range(0, steps, 256):
        sel = slice(k, k + 256)
        low[sel] = pos[sel, :, 2] + (rot[sel, :, 2, :] @ points.T).min(axis=2)
    require(low.min() >= -RIGID_MM and low[end, 2].min() > 30, "Invalid scan clearance")
    drift = np.empty(3)
    for i in range(3):
        delta = pos[end, i] - pos[-1, i]
        turn = rot[end, i] - rot[-1, i]
        moved = np.linalg.norm(turn @ points.T + delta[:, :, None], axis=1)
        drift[i] = moved.max()
    require(drift.max() <= RIGID_MM, "Scan vertices moved during free rest")
    return {
        "safety": safety,
        "posture": posture,
        "air_steps": windows,
        "peak_lift_mm": (pos[:, :, 2].max(0) - RADIUS).tolist(),
        "last_touch_step": int(np.flatnonzero(touch.any(1))[-1]) + 1,
        "rest_steps": [steps - REST, steps],
        "rest_s": REST / HZ,
        "vertex_drift_mm": drift.tolist(),
        "upper_clearance_mm": float(low[end, 2].min()),
        "final_mm": pos[-1].tolist(),
        **final,
    }


def verify_mt(samples, regions, result, ticks):
    """Match raw optical depth and pressure on the same fingers for every carry."""
    require(
        len(samples) == ticks
        and ticks > 0
        and all(
            row["tick"] == i
            and row["sensor_ticks"] == [i, i]
            and row["step"] == i * SUBSTEPS
            and 0 <= row["matrix_error"] < 2e-6
            for i, row in enumerate(samples, 1)
        ),
        "MT and displayed physics out of sync",
    )
    steps = np.arange(1, ticks + 1) * SUBSTEPS
    require(steps[-1] == result["rest_steps"][1], "Incomplete MT recording")
    report = {"lag_ticks": 0, "max_matrix_error": max(row["matrix_error"] for row in samples)}
    for side, bodies in zip(SIDES, (BODIES[:1], BODIES[1:]), strict=True):
        targets = ["/World/Objects/" + name for name in bodies]
        require(all(row[side]["targets"] == targets for row in samples), "Wrong MT target")
        depth, marker, pressure = (
            np.asarray([row[side][key] for row in samples])
            for key in ("depth_mm", "marker_mm", "pressure")
        )
        labels = np.asarray(regions[side])
        require(
            depth.shape == marker.shape == (ticks, 5)
            and pressure.shape == (ticks, 451)
            and labels.shape == (451,)
            and all(np.isfinite(a).all() and a.min() >= 0 for a in (depth, marker, pressure)),
            "Invalid raw MT evidence",
        )
        tips = []
        for digit in DIGITS:
            mask = labels == digit + "_tip"
            require(mask.any(), "Missing MT fingertip region")
            tips.append(pressure[:, mask].max(1))
        tips = np.column_stack(tips)
        active = (depth > 0.15) & (tips > 0)
        for name in bodies:
            first, last = result["air_steps"][name]
            raised = (steps >= first) & (steps <= last)
            count = active[raised].sum(1)
            require(raised.any() and np.all(count >= 3), "Missing three-finger MT for " + name)
            report[name] = {
                "hand": side,
                "ticks": (np.flatnonzero(raised)[[0, -1]] + 1).tolist(),
                "min_active": int(count.min()),
                "peak_depth_mm": depth[raised].max(0).tolist(),
                "peak_pressure": tips[raised].max(0).tolist(),
            }
        rest = steps >= result["rest_steps"][0]
        require(not depth[rest].any() and not pressure[rest].any(), "MT active after withdrawal")
    return report
