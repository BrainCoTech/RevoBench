"""Audit bimanual support, free rolling and table return at the PhysX substep rate."""

from collections import defaultdict
from functools import lru_cache
from math import isfinite
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

from .safety import RIGID_MM, require, verify_hand_posture, verify_motion

TASK = "proposal_63_ball_plate_level"
MODELS = Path(__file__).parents[1] / "models"
BODIES = ("platter", "golf", "coaster")
SIDES = ("left", "right")
DIGITS = ("thumb", "index", "middle", "ring", "little")
# At 110 mm the closed stone scan displaces 45.60 cm³ (2.49 g/cm³).
MASSES = (0.500, 0.046, 0.1135)
MATERIALS = ((0.95, 0.85, 0.0), (0.35, 0.25, 0.0), (0.65, 0.55, 0.0))
HZ = 480
SUBSTEPS = 8
DESK = np.array([0, 0, 0.8225])
START = np.array([[0, 290, 0.2], [0, 290, 26.0], [0, 732, 0.2]])
SCALE = 1150.0
BALL_MM = 21.5
REST = 2 * HZ


@lru_cache
def geometry():
    """Recover the real scanned vertex clouds, independently of the motion plan."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / f"{TASK}.usdc"))
    hulls = []
    for name in BODIES:
        obj = stage.GetPrimAtPath("/World/Objects/" + name)
        v = np.vstack([np.asarray(p.GetAttribute("points").Get()) for p in obj.GetChildren()])
        v = np.unique(v.astype(float), axis=0) * 1000
        hulls.append(v[ConvexHull(v).vertices])
        if name == "platter":
            # The contact point can be in the middle of a long triangle. Measure
            # to samples ON the scan, including face centres and edge midpoints.
            triangles = (
                np.vstack(
                    [
                        np.asarray(p.GetAttribute("points").Get(), float)[
                            np.asarray(p.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3)
                        ]
                        for p in obj.GetChildren()
                    ]
                )
                * 1000
            )
            mid = (triangles + np.roll(triangles, 1, axis=1)) / 2
            surface = cKDTree(np.vstack([v, triangles.mean(1), mid.reshape(-1, 3)]))
    return hulls, surface


@lru_cache
def reporting_names():
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    return frozenset(
        p.GetName()
        for p in stage.GetPrimAtPath("/revotron_bimanual").GetChildren()
        if p.GetAttribute("physxContactReport:threshold").Get() == 0
    )


# The usable floor ends before the steep transition at about 81 scan mm.
# Use an inscribed disk of radius 78 scan mm, excluding the flared outer lip.
EFFECTIVE_MM = 78 * SCALE / 1000


def lowest(pos, rot):
    """Height of the real lowest platter vertex, including any pitch and roll."""
    vertices = geometry()[0][0]
    return pos[:, 0, 2] + (rot[:, 0, 2] @ vertices.T).min(1)


def excursion(pos, rot, i):
    """Maximum displacement from the final pose over the entire scanned surface."""
    vertices = geometry()[0][i]
    worst = 0.0
    for j in range(0, len(pos), 128):
        window = slice(j, j + 128)
        delta = rot[window, i] - rot[-1, i]
        motion = vertices @ delta.transpose(0, 2, 1) + pos[window, i, None] - pos[-1, i]
        worst = max(worst, np.linalg.norm(motion, axis=-1).max())
    return float(worst)


def balance(pos, rot):
    ball = np.einsum("ni,nij->nj", pos[:, 1] - pos[:, 0], rot[:, 0])
    radius = np.linalg.norm(ball[:, :2], axis=1)
    tilt = np.degrees(np.arccos(np.clip(rot[:, 0, 2, 2], -1, 1)))
    require(tilt.max() <= 3, "Plate tilted too far")
    require(radius.max() <= EFFECTIVE_MM / 2, "Ball left the central half-radius")
    require(np.all((ball[:, 2] > BALL_MM) & (ball[:, 2] < BALL_MM + 6)), "Ball off plate")
    return {
        "effective_radius_mm": EFFECTIVE_MM,
        "max_offset_mm": float(radius.max()),
        "max_radius_fraction": float(radius.max() / EFFECTIVE_MM),
        "final_offset_mm": float(radius[-1]),
        "max_tilt_deg": float(tilt.max()),
    }


def check_rim(rows, links, pos, rot):
    """Locate actual contacts on opposing flanges and check thumb opposition."""
    require(rows, "No rim contacts")
    samples = np.asarray(rows)
    t, hand, finger, slot = samples[:, :4].astype(int).T
    point = samples[:, 4:]
    offset = links[t, slot, :3] - point
    local = np.einsum("ni,nij->nj", (point - DESK) * 1000 - pos[t, 0], rot[t, 0])
    r = np.linalg.norm(local[:, :2], axis=1)
    require(
        np.all((r > 110) & (r < 152))
        and np.all(local[:, 0] * (2 * hand - 1) > 100)
        and geometry()[1].query(local)[0].max() < 4,
        "Fingertip off the scanned rim",
    )
    axial = np.einsum("ij,ij->i", offset, rot[t, 0, :, 2])
    require(
        np.linalg.norm(offset, axis=1).max() < 0.040
        and np.all(np.where(finger == 0, axial, -axial) > 0),
        "Thumb must oppose the supporting fingers",
    )
    return [float(r.min()), float(r.max())]


def contact_history(contacts, names, links, pos, rot):
    n = len(pos)
    pairs = defaultdict(float)
    loads = np.zeros((n, 2, 5))
    desk = np.zeros(n)
    ball = np.zeros(n)
    touch = np.zeros(n, bool)
    table = np.zeros(n, bool)
    grip = []
    robot = set(names)
    actors = robot.union(BODIES, {"desk"})
    fingers = {
        f"{side}_{digit}_DIP_Link": (i, d)
        for i, side in enumerate(SIDES)
        for d, digit in enumerate(DIGITS)
    }
    slots = {name: names.index(name) for name in fingers}
    for step, a, b, kind, force, depth, x, y, z, nx, ny, nz in contacts:
        require(
            1 <= step <= n
            and step == int(step)
            and a in actors
            and b in actors
            and a != b
            and kind in ("soft", "rigid")
            and force >= 0
            and all(map(isfinite, (force, depth, x, y, z, nx, ny, nz))),
            "Invalid PhysX contact",
        )
        t = int(step) - 1
        pairs[a, b, kind] = max(pairs[a, b, kind], depth)
        if b in robot or (b == "desk" and a not in robot):
            a, b = b, a
        if a in robot:
            if b in robot or b == "desk":
                continue  # verify_motion checks all robot/robot and robot/table pairs.
            require(b != "golf", "Robot touched the golf ball")
            require(b == "platter" and a in fingers, "Unexpected contact with " + b)
            hand, digit = fingers[a]
            grip.append((t, hand, digit, slots[a], x, y, z))
            touch[t] = True
            loads[t, hand, digit] += force
        else:
            require(kind == "rigid", "Unexpected object compliance")
            if a == "desk":
                require(b != "golf", "Golf ball hit table")
                if b == "platter":
                    table[t] = True
                    desk[t] += force
            else:
                require({a, b} == {"platter", "golf"}, "Coaster struck")
                ball[t] += force

    elbow = links[:, [names.index("Link4_L"), names.index("Link4_R")], 2].max()
    safety = verify_motion(elbow, pairs, robot)
    safety["robot_ball_contacts"] = 0
    safety["rim_contact_radius_mm"] = check_rim(grip, links, pos, rot)
    return safety, loads, desk, table, ball, touch


def carry(pos, low, loads, desk, table, ball, touch):
    """Measure one continuous flight and the translation above the clearance plane."""
    high = np.flatnonzero(low >= 40)
    require(len(high), "Plate must clear the table by 40 mm")
    raised = np.flatnonzero(low > 2)
    before = np.flatnonzero(table[: raised[0]])
    after = np.flatnonzero(table[raised[-1] + 1 :])
    require(len(before) and len(after), "Missing table support")
    lift = int(before[-1] + 1)
    land = int(raised[-1] + 1 + after[0])
    require(lift > HZ // 4 and desk[: HZ // 4].mean() > 1, "No initial desk load")
    require(not table[lift:land].any(), "Table strike during carry")
    require((desk[land:] > 0).all(), "Plate bounced on landing")
    require((ball[lift:land] > 0).all(), "Lost ball support during carry")
    live = loads[lift:land] > 0.005
    require(live[:, :, 0].all() and (live.sum(2) >= 3).all(), "Lost bilateral rim support")
    planar = pos[:, 0, :2]
    travel = np.linalg.norm(planar[high[-1]] - planar[high[0]])
    final = np.linalg.norm(planar[-1] - planar[0])
    require(
        (low[high[0] : high[-1] + 1] >= 40).all() and min(travel, final) >= 200,
        "Need 200 mm of horizontal translation while raised",
    )
    speed = np.linalg.norm(pos[land, 0] - pos[land - 5, 0]) * HZ / 5000
    require(speed < 0.10, "Hard landing")
    tail = slice(-REST - 1, None)
    require(
        land < len(pos) - REST
        and not touch[tail].any()
        and (low[tail] <= RIGID_MM).all()
        and (ball[tail] > 0).all(),
        "Need two seconds of hands-free plate and ball support",
    )
    return {
        "lift_step": lift + 1,
        "land_step": land + 1,
        "supported_steps": land - lift,
        "min_fingers": live.sum(2).min(0).tolist(),
        "min_ball_support_N": float(ball[lift:land].min()),
        "min_load_N": loads[lift:land].sum(2).min(0).tolist(),
        "max_clearance_mm": float(low.max()),
        "travel_above_40mm": float(travel),
        "final_displacement_mm": float(final),
        "landing_speed_m_s": float(speed),
    }


def final_state(links, names, pos, rot):
    tail = slice(-REST - 1, None)
    drift = [excursion(pos[tail], rot[tail], i) for i in range(3)]
    require(max(drift) <= RIGID_MM, "Objects have not settled for two seconds")
    coaster = excursion(pos, rot, 2)
    require(coaster <= RIGID_MM, "Coaster moved")
    gap = np.linalg.norm(pos[-1, 0, :2] - pos[-1, 2, :2]) - (0.130551 * SCALE + 55)
    require(0 < gap < 50, "Set the plate beside the coaster")
    posture = {}
    for side in SIDES:
        palm = links[:, names.index(side + "_hand_base_link")]
        posture[side] = verify_hand_posture(palm[:, 3:], side)
        distance = np.linalg.norm((palm[tail, :3] - DESK) * 1000 - pos[tail, 0], axis=1)
        require(distance.min() > 300, "Hand did not withdraw")
    require(
        np.linalg.norm(links[tail, :, :3] - links[-1, :, :3], axis=-1).max() < 0.001,
        "Arms still moving in final hold",
    )
    return {
        "settled_motion_mm": drift,
        "coaster_motion_mm": coaster,
        "coaster_gap_mm": float(gap),
        "settled_s": REST / HZ,
        "posture": posture,
    }


def verify(*, poses, links, names, contacts, masses, materials, plan_ticks, steps):
    poses, links = np.asarray(poses, float), np.asarray(links, float)
    require(
        steps == plan_ticks * SUBSTEPS
        and steps >= 4 * HZ
        and len(names) == 66
        and set(names) == reporting_names(),
        "Incomplete 480 Hz evidence",
    )
    for arr, count in ((poses, 3), (links, 66)):
        require(
            arr.shape == (steps, count, 7)
            and np.isfinite(arr).all()
            and np.allclose(np.linalg.norm(arr[:, :, 3:], axis=2), 1, atol=1e-5),
            "Invalid body or link poses",
        )
    require(np.shape(masses) == (3,) and np.allclose(masses, MASSES), "Unexpected masses")
    for actual, count, wanted in zip(materials, (81, 6, 1), MATERIALS, strict=True):
        require(
            np.shape(actual) == (count, 3) and np.allclose(actual, wanted),
            "Unexpected collision sectors, friction or restitution",
        )
    pos = (poses[:, :, :3] - DESK) * 1000
    rot = Rotation.from_quat(poses[:, :, 3:].reshape(-1, 4)).as_matrix().reshape(steps, 3, 3, 3)
    require(
        np.allclose(pos[0], START, atol=0.5)
        and np.allclose(rot[0], np.eye(3), atol=0.01)
        and np.linalg.norm(np.diff(pos, axis=0), axis=2).max() < 1.5
        and np.linalg.norm(np.diff(rot, axis=0), axis=(2, 3)).max() < 0.025,
        "Wrong initial state or discontinuous object motion",
    )
    low = lowest(pos, rot)
    names = list(names)
    safety, loads, desk, table, ball, touch = contact_history(contacts, names, links, pos, rot)
    return {
        "safety": safety,
        "platter": carry(pos, low, loads, desk, table, ball, touch),
        "golf": balance(pos, rot),
        **final_state(links, names, pos, rot),
    }


def verify_mt(samples, regions, result, ticks):
    """Check both hands at every 60 Hz display pose between lift and landing."""
    require(
        len(samples) == ticks
        and all(
            row["tick"] == t and row["step"] == t * SUBSTEPS and 0 <= row["matrix_error"] < 2e-6
            for t, row in enumerate(samples, 1)
        ),
        "MT and Viewer out of sync",
    )
    report = {"max_matrix_error": max(s["matrix_error"] for s in samples), "lag_ticks": 0}
    steps = np.arange(1, ticks + 1) * SUBSTEPS
    for side in SIDES:
        require(
            all(s[side]["targets"] == ["/World/Objects/platter"] for s in samples),
            "Wrong MT target",
        )
        depth = np.array([s[side]["depth_mm"] for s in samples])
        channels = np.array([s[side]["pressure"] for s in samples])
        labels = np.asarray(regions[side])
        require(
            depth.shape == (ticks, 5)
            and channels.shape == (ticks, 451)
            and labels.shape == (451,)
            and np.isfinite(depth).all()
            and np.isfinite(channels).all()
            and np.all(depth >= 0),
            "Invalid MT observations",
        )
        tips = []
        for finger in DIGITS:
            mask = labels == finger + "_tip"
            require(mask.any(), "Missing tip taxels")
            tips.append(channels[:, mask].max(1))
        pressure = np.column_stack(tips)
        active = (depth > 0.15) & (pressure > 0)
        held = (steps >= result["platter"]["lift_step"]) & (steps < result["platter"]["land_step"])
        require(held.any() and (active[held].sum(1) >= 3).all(), "Lost three-finger MT on " + side)
        tail = slice(-(REST // SUBSTEPS + 1), None)
        require(
            not depth[tail].any() and not pressure[tail].any(),
            "MT still active after withdrawal",
        )
        report[side] = {
            "peak_depth_mm": depth.max(0).tolist(),
            "peak_pressure": pressure.max(0).tolist(),
            "min_depth_mm_in_air": depth[held].min(0).tolist(),
            "min_pressure_in_air": pressure[held].min(0).tolist(),
            "grip_ticks": (np.flatnonzero(held)[[0, -1]] + 1).tolist(),
            "min_fingers": int(active[held].sum(1).min()),
        }
    return report
