"""Evidence for a rim pinch and two-sided scrub with the scanned sponge."""

from collections import defaultdict
from functools import lru_cache
from math import isfinite
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

from .safety import RIGID_MM, require, verify_hand_posture, verify_motion

TASK = "proposal_58_wipe_plate_faces"
MODELS = Path(__file__).parents[1] / "models"
BODIES = ("dish", "pad")
SIDES = ("left", "right")
DIGITS = ("thumb", "index", "middle", "ring", "little")
MASSES = (0.180, 0.045)
MATERIALS = ((0.95, 0.85, 0.0), (0.85, 0.65, 0.0))
HZ = 480
SUBSTEPS = 8
DESK = np.array([0, 0, 0.8225])
START = np.array([[-485, 141, 0.2], [242, 420, 0.2]])
YAW = (0, 90)
SCALE = 825.0


# Rectangles in the original dish frame in mm, reflected along X on the back.
# The strips are disjoint. None reaches the steep wall or the rim pinch.
ZONES = ((24, 40), (6, 22), (-12, 4))
LANE_Y = (5, 49)
REST = 2 * HZ


@lru_cache
def geometry():
    """Recover the real scanned vertex clouds, independently of the motion plan."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / f"{TASK}.usdc"))
    hulls, surfaces = [], []
    for name in BODIES:
        obj = stage.GetPrimAtPath("/World/Objects/" + name)
        v = np.vstack([np.asarray(p.GetAttribute("points").Get()) for p in obj.GetChildren()])
        v = np.unique(v.astype(float), axis=0) * 1000
        hulls.append(v[ConvexHull(v).vertices])
        surfaces.append(cKDTree(v))
    return hulls, surfaces


@lru_cache
def reporting_names():
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    return frozenset(
        p.GetName()
        for p in stage.GetPrimAtPath("/revotron_bimanual").GetChildren()
        if p.GetAttribute("physxContactReport:threshold").Get() == 0
    )


def heights(pos, rot):
    """Lowest mesh points, accounting for tilt and the actual feet of the dish."""
    hulls, _ = geometry()
    low = np.empty(pos.shape[:2])
    for i, v in enumerate(hulls):
        for j in range(0, len(pos), 256):
            k = slice(j, j + 256)
            low[k, i] = (rot[k, i, 2] @ v.T).min(1) + pos[k, i, 2]
    return low


def rest_motion(pos, rot):
    """Worst excursion of any scanned vertex from its final pose."""
    drift = []
    for i, v in enumerate(geometry()[0]):
        last = v @ rot[-1, i].T + pos[-1, i]
        worst = 0.0
        for j in range(len(pos) - REST - 1, len(pos), 64):
            k = slice(j, j + 64)
            points = v @ rot[k, i].transpose(0, 2, 1) + pos[k, i, None]
            worst = max(worst, np.linalg.norm(points - last, axis=2).max())
        drift.append(float(worst))
    require(max(drift) <= RIGID_MM, "Objects have not settled for two seconds")
    return drift


def check_grip(rows, i, links, pos, rot):
    """Check fingertip positions and opposition, including throughout inversion."""
    require(rows, "No fingertip contacts")
    a = np.asarray(rows)
    t, digit, slot = a[:, :3].astype(int).T
    point = a[:, 3:]
    offset = links[t, slot, :3] - point
    require(np.linalg.norm(offset, axis=1).max() < 0.040, "Contact outside distal finger")
    local = np.einsum("ni,nij->nj", (point - DESK) * 1000 - pos[t, i], rot[t, i])
    require(geometry()[1][i].query(local)[0].max() < 4, "Grip contact off the scanned surface")
    if i == 0:
        radius = np.linalg.norm(local[:, :2], axis=1)
        require((radius > 70).all() and (radius < 112).all(), "Lost the rim pinch")
        axis = rot[t, 0, :, 2]
    else:
        require((np.abs(local[:, 0]) > 20).all(), "Grip outside sponge sides")
        axis = -rot[t, 1, :, 0]
    separation = np.einsum("ij,ij->i", offset, axis)
    require(np.all(np.where(digit == 0, separation, -separation) > 0), "Wrong side of grip")


def contact_history(contacts, names, links, pos, rot):
    n = len(pos)
    forces = np.zeros((n, 2, 5))
    desk = np.zeros((n, 2))
    touch = np.zeros((n, 2), bool)
    on_desk = np.zeros_like(touch)
    grip = [[], []]
    wipes = []
    pairs = defaultdict(float)
    fingers = {
        f"{side}_{finger}_DIP_Link": (i, d)
        for i, side in enumerate(SIDES)
        for d, finger in enumerate(DIGITS)
    }
    robot = set(names)
    actors = robot.union(BODIES, {"desk"})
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
        if a in BODIES and b in BODIES:
            require(kind == "rigid", "Unexpected object compliance")
            if force > 0.002:
                # PhysX normals point from actor 1 to actor 0.
                sign = 1 if a == "pad" else -1
                wipes.append((t, force, x, y, z, nx * sign, ny * sign, nz * sign))
            continue
        if a in BODIES:
            a, b = b, a
        if b not in BODIES:
            continue  # Arm/arm and arm/desk pairs are checked below.
        i = BODIES.index(b)
        if a == "desk":
            require(kind == "rigid", "Unexpected table compliance")
            desk[t, i] += force
            on_desk[t, i] = True
        else:
            require(a in fingers and fingers[a][0] == i, "Unexpected hand or link on " + b)
            d = fingers[a][1]
            touch[t, i] = True
            grip[i].append((t, d, slots[a], x, y, z))
            forces[t, i, d] += force

    elbow = links[:, [names.index("Link4_L"), names.index("Link4_R")], 2].max()
    safety = verify_motion(elbow, pairs, robot)
    for i in range(2):
        check_grip(grip[i], i, links, pos, rot)
    live = forces > 0.005
    support = live[:, :, 0] & (live.sum(2) >= 3)
    return desk, on_desk, touch, support, forces, wipes, safety


def flight(low, pos, desk, on_desk, touch, support):
    """Bracket the full unassisted interval with measured table contacts."""
    spans = []
    events = {}
    n = len(low)
    for i, name in enumerate(BODIES):
        raised = np.flatnonzero(low[:, i] > 2)
        require(len(raised) and low[:, i].max() > 60, "Missing lift of " + name)
        before = np.flatnonzero(on_desk[: raised[0], i])
        after = np.flatnonzero(on_desk[raised[-1] + 1 :, i])
        require(len(before) and len(after), "Missing table support for " + name)
        lift = int(before[-1] + 1)
        land = int(raised[-1] + 1 + after[0])
        require(
            lift > HZ // 4 and desk[: HZ // 4, i].mean() > 0.2,
            "Missing initial support",
        )
        require(not on_desk[lift:land, i].any(), "Table strike during manipulation")
        if name == "dish":
            require((desk[land:, i] > 0).all(), "Plate bounced or left the table again")
        require(support[lift:land, i].all(), "Lost fingertip support for " + name)
        speed = np.linalg.norm(pos[land, i] - pos[land - 5, i]) * HZ / 5000
        require(speed < 0.15, "Hard landing of " + name)
        tail = slice(-REST - 1, None)
        require(
            land < n - REST
            and not touch[tail, i].any()
            and (desk[tail, i] > 0).all()
            and (low[tail, i] <= RIGID_MM).all(),
            "Need two seconds of hands-free desk support",
        )
        spans.append((lift, land))
        events[name] = {
            "lift_step": lift + 1,
            "land_step": land + 1,
            "max_lift_mm": float(low[:, i].max()),
            "landing_speed_m_s": float(speed),
            "supported_steps": land - lift,
        }
    require(spans[0][1] < spans[1][1], "Set the plate down first")
    return spans, events


def stroke(t, normal_load, local, pad, sign):
    """Require travel while loaded and a direction reversal in plate coordinates."""
    x, y, _ = local.T
    lane = (y >= LANE_Y[0]) & (y <= LANE_Y[1])
    x = sign * x
    counts = []
    for left, right in ZONES:
        inside = lane & (x >= left) & (x <= right)
        count = len(np.unique(t[inside]))
        require(count >= HZ // 24, "Missing scrub zone")
        counts.append(count)
    times = np.unique(t)
    require(len(times) >= HZ // 2, "Insufficient loaded wipe time")
    # Integrate motion of the sponge itself only across consecutive loaded
    # samples. Contact-manifold changes alone cannot contribute any travel.
    dx = sign * np.diff(pad[times, 0])
    dx[np.diff(times) != 1] = 0
    turn = np.argmin(sign * pad[times, 0])
    outbound = float(-dx[:turn].sum())
    inbound = float(dx[turn:].sum())
    extent = float(np.ptp(pad[times, 0]))
    require(min(inbound, outbound) >= 16 and extent >= 38, "Missing back-and-forth wipe")
    return {
        "steps": [int(t.min() + 1), int(t.max() + 1)],
        "zone_steps": counts,
        "loaded_seconds": len(times) / HZ,
        "loaded_travel_mm": [outbound, inbound],
        "span_mm": extent,
        "normal_impulse_Ns": float(normal_load.sum() / HZ),
    }


def wipe_checks(wipes, pos, rot, low, spans):
    """Find the two strokes using the measured forces, normals and body transforms."""
    require(wipes, "No sponge/plate contacts")
    w = np.asarray(wipes)
    t = w[:, 0].astype(int)
    require(
        t.min() > max(s[0] for s in spans) and t.max() < min(s[1] for s in spans),
        "Both objects must be held during wiping",
    )
    points = (w[:, 2:5] - DESK) * 1000
    local = np.einsum("ni,nij->nj", points - pos[t, 0], rot[t, 0])
    sponge = np.einsum("ni,nij->nj", points - pos[t, 1], rot[t, 1])
    pad = np.einsum("ni,nij->nj", pos[:, 1] - pos[:, 0], rot[:, 0])
    # The scanned sponge frame starts at its lower face. Check the centre of the foam.
    center_z = pad[t, 2] + 13.75 * (rot[t, 1, :, 2] * rot[t, 0, :, 2]).sum(1)
    normals = w[:, 5:]
    dot = np.einsum("ij,ij->i", normals, rot[t, 0, :, 2])
    side = np.sign(dot)
    require(
        np.allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-4)
        and (np.abs(dot) > 0.8).all()
        and (side * center_z > 15).all()
        and (np.linalg.norm(local[:, :2], axis=1) < 66).all()
        and (sponge[:, 2] < 5).all()
        and geometry()[1][0].query(local)[0].max() < 4
        and geometry()[1][1].query(sponge)[0].max() < 5,
        "Contact outside the scanned working surfaces",
    )
    cosine = rot[:, 0, 2, 2]
    result = {}
    for sign, name, minimum in ((1, "inside", 0.85), (-1, "outside", 0.35)):
        mask = side == sign
        require(mask.any() and (sign * cosine[t[mask]] > minimum).all(), "Unexposed " + name)
        result[name] = stroke(t[mask], w[mask, 1], local[mask], pad, sign)
    a, b = result["inside"]["steps"]
    c, d = result["outside"]["steps"]
    land = spans[0][1]
    require(
        b + HZ // 2 < c
        and d + HZ // 2 < land
        and np.linalg.norm(pad[b : c - 1], axis=1).max() > 170
        and cosine[d:land].max() > 0.93,
        "Incomplete withdrawal or inversion sequence",
    )
    turned = np.flatnonzero(cosine < 0.85)
    require(turned[0] >= b and turned[-1] < land, "Turned on the table or before wiping")
    clear = float(low[a - 1 : turned[-1] + 1, 0].min())
    require(clear > 25, "Not enough clearance during the turn")
    result["turn_clearance_mm"] = clear
    result["max_tilt_deg"] = float(np.rad2deg(np.arccos(cosine.min())))
    return result


def final_state(links, names, pos, rot):
    tail = slice(-REST - 1, None)
    require((rot[tail, :, 2, 2] > np.cos(np.deg2rad(3))).all(), "Return both objects upright")
    drift = rest_motion(pos, rot)
    posture = {}
    for i, side in enumerate(SIDES):
        palm = links[:, names.index(side + "_hand_base_link")]
        posture[side] = verify_hand_posture(palm[:, 3:], side)
        distance = np.linalg.norm((palm[tail, :3] - DESK) * 1000 - pos[tail, i], axis=1)
        require(distance.min() > 280, "Hand did not withdraw")
    require(
        np.linalg.norm(links[tail, :, :3] - links[-1, :, :3], axis=-1).max() < 0.001,
        "Arms still moving in final hold",
    )
    return {
        "final_tilt_deg": np.rad2deg(np.arccos(np.clip(rot[-1, :, 2, 2], -1, 1))).tolist(),
        "settled_motion_mm": drift,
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
    for arr, count in ((poses, 2), (links, 66)):
        require(
            arr.shape == (steps, count, 7)
            and np.isfinite(arr).all()
            and np.allclose(np.linalg.norm(arr[:, :, 3:], axis=2), 1, atol=1e-5),
            "Invalid body or link poses",
        )
    require(np.shape(masses) == (2,) and np.allclose(masses, MASSES), "Unexpected masses")
    for actual, count, wanted in zip(materials, (81, 1), MATERIALS, strict=True):
        require(
            np.shape(actual) == (count, 3) and np.allclose(actual, wanted),
            "Unexpected collision sectors, friction or restitution",
        )
    pos = (poses[:, :, :3] - DESK) * 1000
    rot = Rotation.from_quat(poses[:, :, 3:].reshape(-1, 4)).as_matrix().reshape(steps, 2, 3, 3)
    require(
        np.allclose(pos[0], START, atol=0.5)
        and np.allclose(rot[0], Rotation.from_euler("z", YAW, degrees=True).as_matrix(), atol=0.01)
        and np.linalg.norm(np.diff(pos, axis=0), axis=2).max() < 1.5
        and np.linalg.norm(np.diff(rot, axis=0), axis=(2, 3)).max() < 0.025,
        "Wrong initial state or discontinuous object motion",
    )
    names = list(names)
    low = heights(pos, rot)
    desk, table, touch, support, forces, wipes, safety = contact_history(
        contacts, names, links, pos, rot
    )
    spans, events = flight(low, pos, desk, table, touch, support)
    for i, (lift, land) in enumerate(spans):
        grip = forces[lift:land, i]
        events[BODIES[i]]["min_fingers"] = int((grip > 0.005).sum(1).min())
        events[BODIES[i]]["min_load_N"] = float(grip.sum(1).min())
    return {
        "safety": safety,
        **events,
        **wipe_checks(wipes, pos, rot, low, spans),
        **final_state(links, names, pos, rot),
    }


def verify_mt(samples, regions, result, ticks):
    """Check both raw MT targets at every 60 Hz display pose throughout each lift."""
    require(
        len(samples) == ticks
        and all(
            row["tick"] == t and row["step"] == t * SUBSTEPS and 0 <= row["matrix_error"] < 2e-6
            for t, row in enumerate(samples, 1)
        ),
        "MT and Viewer out of sync",
    )
    report = {"max_matrix_error": max(s["matrix_error"] for s in samples)}
    steps = np.arange(1, ticks + 1) * SUBSTEPS
    for side, body in zip(SIDES, BODIES, strict=True):
        require(
            all(s[side]["targets"] == ["/World/Objects/" + body] for s in samples),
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
        held = (steps >= result[body]["lift_step"]) & (steps < result[body]["land_step"])
        require(held.any() and (active[held].sum(1) >= 3).all(), "Lost three-finger MT on " + side)
        require(not depth[-1].any() and not pressure[-1].any(), "MT still active after withdrawal")
        report[side] = {
            "peak_depth_mm": depth.max(0).tolist(),
            "peak_pressure": pressure.max(0).tolist(),
            "grip_ticks": (np.flatnonzero(held)[[0, -1]] + 1).tolist(),
            "min_fingers": int(active[held].sum(1).min()),
        }
    return report
