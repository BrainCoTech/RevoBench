"""Reconstruct the transfer in both moving cup frames. Distances in mm."""

from collections import defaultdict
from functools import lru_cache
from math import isfinite
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .safety import RIGID_MM, require, verify_hand_posture, verify_motion

TASK = "proposal_72_cup_to_cup_ball"
MODELS = Path(__file__).parents[1] / "models"
BODIES = ("source", "receiver", "golf")
MASSES = (0.060, 0.060, 0.046)
OUTSIDE = (0.95, 0.85, 0.0)
INSIDE = (0.33, 0.26, 0.0)
BALL = (0.32, 0.25, 0.0)
DIGITS = ("thumb", "index", "middle", "ring", "little")
SIDES = ("left", "right")
HZ = 480
SUBSTEPS = 8
DESK = np.array([0.0, 0.48, 0.8225])
RADIUS = 21.5
SCALE = np.array([1.40, 1.54])
# Top of the base plate, fitted to the raised scan detail beneath the ball.
FLOOR = np.array([11.82, 12.36])
HEIGHT = SCALE * [63.6, 61.15]
INNER = SCALE * [24.4, 22.25]
RIM = SCALE * [30.35, 28.55]
START = np.array([[-190, 0, 0.15], [190, 0, 0.15], [-190, 0, FLOOR[0] + RADIUS + 0.35]])


@lru_cache
def reporting_names():
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    return frozenset(
        link.GetName()
        for link in stage.GetPrimAtPath("/revotron_bimanual").GetChildren()
        if link.GetAttribute("physxContactReport:threshold").Get() == 0
    )


@lru_cache
def vertices(name):
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / f"{TASK}.usdc"))
    mesh = stage.GetPrimAtPath(f"/World/Objects/{name}/scan")
    return np.asarray(mesh.GetAttribute("points").Get(), float) * 1000


@lru_cache
def hull(name):
    v = vertices(name)
    return v[ConvexHull(v).vertices]


def scan_bounds(pos, rot):
    """A positive projected gap on either axis separates the entire scanned cups."""
    limits = []
    for i, name in enumerate(BODIES[:2]):
        points = hull(name)
        rows = []
        for start in range(0, len(pos), 128):
            s = slice(start, start + 128)
            world = rot[s, i, [0, 2], :] @ points.T + pos[s, i, [0, 2], None]
            rows.append(np.stack((world.min(2), world.max(2)), axis=1))
        limits.append(np.concatenate(rows))
    blue, orange = limits
    gap = np.maximum(orange[:, 0, 0] - blue[:, 1, 0], blue[:, 0, 1] - orange[:, 1, 1])
    require(gap.min() > 0, "Cup scans overlap or lack separation")
    low = np.column_stack((blue[:, 0, 1], orange[:, 0, 1]))
    require(low.min() >= -RIGID_MM, "Cup below table")
    return low, float(gap.min())


def rim_gap(pos, rot):
    """3-D distance between the two rolled outer edges.

    Project points from the tilted lip onto the other circle analytically.
    The sampled minimum is an upper bound, within pi * radius / 4096 mm.
    """
    theta = np.arange(4096) * (2 * np.pi / 4096)
    local = np.column_stack(
        (RIM[0] * np.cos(theta), RIM[0] * np.sin(theta), np.full_like(theta, HEIGHT[0]))
    )
    relative = (local @ rot[0].T + pos[0] - pos[1]) @ rot[1]
    radial = np.linalg.norm(relative[:, :2], axis=1)
    return float(np.hypot(radial - RIM[1], relative[:, 2] - HEIGHT[1]).min())


def scanned_lip_gap(pos, rot):
    """Independent upper bound using points on the actual flared scan edges."""
    from scipy.spatial import cKDTree

    edges = []
    for i, name in enumerate(BODIES[:2]):
        v = vertices(name)
        lip = (v[:, 2] > HEIGHT[i] - 5) & (np.linalg.norm(v[:, :2], axis=1) > RIM[i] - 1)
        edges.append(v[lip] @ rot[i].T + pos[i])
    return float(cKDTree(edges[0]).query(edges[1])[0].min())


def contact_history(contacts, names, links, pos, rot):
    n = len(pos)
    robot = set(names)
    actors = robot.union(BODIES, {"desk"})
    fingers = {
        f"{side}_{digit}_DIP_Link": (i, j)
        for i, side in enumerate(SIDES)
        for j, digit in enumerate(DIGITS)
    }
    slots = np.array([[names.index(f"{s}_{d}_DIP_Link") for d in DIGITS] for s in SIDES])
    pairs = defaultdict(float)
    desk, ball = np.zeros((2, n, 2))
    table, touch = np.zeros((2, n, 2), bool)
    pads = np.zeros((n, 2, 5))
    hits, inside = [], []
    for step, a, b, kind, force, depth, x, y, z in contacts:
        require(
            1 <= step <= n
            and step == int(step)
            and a in actors
            and b in actors
            and a != b
            and kind in ("soft", "rigid")
            and force >= 0
            and all(map(isfinite, (force, depth, x, y, z))),
            "Invalid contact report",
        )
        k = int(step) - 1
        pairs[a, b, kind] = max(pairs[a, b, kind], depth)
        if "golf" in (a, b):
            other = b if a == "golf" else a
            require(other in BODIES[:2] and kind == "rigid", f"Golf ball hit {other}")
            i = BODIES.index(other)
            ball[k, i] += force
            inside.append((k, i, force, x, y, z))
            continue
        if a not in BODIES and b not in BODIES:
            continue  # Robot/table and self contacts are checked by verify_motion.
        cup, other = (a, b) if a in BODIES else (b, a)
        i = BODIES.index(cup)
        if other == "desk":
            require(kind == "rigid", "Invalid desk contact")
            table[k, i] = True
            desk[k, i] += force
            continue
        require(other in fingers and fingers[other][0] == i, f"Wrong grasp on {cup}: {other}")
        digit = fingers[other][1]
        touch[k, i] = True
        hits.append((k, i, digit, x, y, z))
        if kind == "soft":
            pads[k, i, digit] += force

    elbow = links[:, [names.index("Link4_L"), names.index("Link4_R")], 2].max()
    safety = verify_motion(elbow, pairs, robot)
    require(hits and inside, "Missing finger or ball contacts")
    hand_hits = np.asarray(hits)
    k, i, digit = hand_hits[:, :3].astype(int).T
    local = np.einsum("ij,ijk->ik", (hand_hits[:, 3:] - DESK) * 1000 - pos[k, i], rot[k, i])
    offset = links[k, slots[i, digit], :3] - hand_hits[:, 3:]
    normal = (offset * rot[k, i, :, 1]).sum(1)
    require(
        np.linalg.norm(offset, axis=1).max() < 0.04
        and np.all(np.where(digit == 0, -normal, normal) > 0),
        "Contact outside reported fingertip",
    )
    radius = np.linalg.norm(local[:, :2], axis=1)
    require(
        np.all(np.where(digit == 0, -local[:, 1], local[:, 1]) > 25)
        and np.all((radius > 33) & (radius <= RIM[i] + 0.5))
        and np.all((local[:, 2] > 6) & (local[:, 2] <= HEIGHT[i] + 0.5)),
        "Fingers must oppose the thumb on the outside wall",
    )

    # Distinguish a ball resting on a base from one wedged at the rim.
    contacts = np.asarray(inside)
    k, i = contacts[:, :2].astype(int).T
    local = np.einsum("ij,ijk->ik", (contacts[:, 3:] - DESK) * 1000 - pos[k, i], rot[k, i])
    base = np.abs(local[:, 2] - FLOOR[i]) < 1.0
    floor = np.zeros_like(ball)
    np.add.at(floor, (k[base], i[base]), contacts[base, 2])
    lip = (i == 0) & (local[:, 2] >= HEIGHT[0] - 6) & (contacts[:, 2] > 0)
    require(lip.any(), "No rolling contact at source lip")
    return safety, desk, table, touch, pads, ball, floor


def crossing(pos, rot, ball, floor):
    local = np.einsum("bci,bcij->bcj", pos[:, 2:3] - pos[:, :2], rot[:, :2])
    radial = np.linalg.norm(local[:, :, :2], axis=2)
    z = local[:, :, 2]
    require(
        floor[: HZ // 2, 0].mean() > 0.3 and np.allclose(z[0, 0], FLOOR[0] + RADIUS, atol=0.5),
        "Ball must start on the blue cup floor",
    )
    exits = np.flatnonzero(z[:, 0] >= HEIGHT[0])
    require(len(exits), "Ball did not exit source")
    out = int(exits[0])
    entries = np.flatnonzero((np.arange(len(pos)) > out) & (z[:, 1] <= HEIGHT[1]))
    require(len(entries), "Ball did not enter receiver")
    receive = int(entries[0])
    require(
        out > HZ // 2
        and receive - out < HZ // 2
        and z[receive - 1, 1] > HEIGHT[1]
        and rot[out, 0, 2, 2] < 0
        and rot[receive, 1, 2, 2] > 0.95,
        "Invalid pour direction or timing",
    )
    require(
        np.all(radial[: out + 1, 0] + RADIUS <= INNER[0] + RIGID_MM)
        and np.all(radial[receive:, 1] + RADIUS <= INNER[1] + RIGID_MM)
        and np.all(z[: out + 1, 0] >= FLOOR[0] + RADIUS - RIGID_MM)
        and np.all(z[receive:, 1] >= FLOOR[1] + RADIUS - RIGID_MM)
        and np.all(z[receive:, 1] <= HEIGHT[1]),
        "Ball crossed a wall or escaped the receiver",
    )
    landed = np.flatnonzero(floor[receive:, 1] > 0)
    require(len(landed) and landed[0] < HZ // 2, "No receiver floor contact")
    catch = receive + int(landed[0])
    require(
        not ball[:out, 1].any()
        and not ball[receive:, 0].any()
        and ball[out - 8 : out + 1, 0].max() > 0,
        "Invalid source/receiver contact sequence",
    )
    # Count forward rolling about the cup's transverse axis relative to its
    # own moving wall, from the last contact on the floor until the exit.
    start = int(np.flatnonzero(floor[:out, 0] > 0)[-1])
    relative = Rotation.from_matrix(
        rot[start : out + 1, 0].transpose(0, 2, 1) @ rot[start : out + 1, 2]
    )
    roll = (relative[1:] * relative[:-1].inv()).as_rotvec()[:, 1].sum()
    travel = z[out, 0] - z[start, 0]
    require(travel > 35 and roll * RADIUS > 0.6 * travel, "No roll along the inside wall")
    gap = rim_gap(pos[receive], rot[receive])
    require(gap < 30, f"Rim distance {gap:.3f} mm")
    return start, out, receive, catch, gap, float(np.degrees(roll))


def verify(*, poses, links, names, contacts, masses, materials, plan_ticks, steps):
    poses, links = np.asarray(poses, float), np.asarray(links, float)
    names = list(names)
    require(
        steps == plan_ticks * SUBSTEPS
        and steps > 3 * HZ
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
    wanted = [[INSIDE, OUTSIDE], [INSIDE, OUTSIDE], [BALL]]
    require(
        len(materials) == 3
        and all(
            np.shape(m) == np.shape(w) and np.allclose(m, w)
            for m, w in zip(materials, wanted, strict=True)
        ),
        "Unexpected contact materials",
    )

    pos = (poses[:, :, :3] - DESK) * 1000
    rot = Rotation.from_quat(poses[:, :, 3:].reshape(-1, 4)).as_matrix().reshape(steps, 3, 3, 3)
    tilt = np.degrees(np.arccos(np.clip(rot[:, :2, 2, 2], -1, 1)))
    require(
        np.linalg.norm(pos[0] - START, axis=1).max() < 1 and tilt[0].max() < 1,
        "Wrong initial placement",
    )
    require(
        np.all(np.linalg.norm(np.diff(pos, axis=0), axis=2) < [1.8, 1.8, 4])
        and np.all(np.linalg.norm(np.diff(rot, axis=0), axis=(2, 3)) < [0.08, 0.08, 0.25]),
        "Discontinuous object motion",
    )
    low, gap = scan_bounds(pos, rot)
    safety, desk, table, touch, pads, ball, floor = contact_history(
        contacts, names, links, pos, rot
    )
    start, out, receive, catch, rim, roll = crossing(pos, rot, ball, floor)
    real_gap = scanned_lip_gap(pos[receive], rot[receive])
    require(real_gap < 30, "Scanned cup rims too far apart")
    transfer = slice(start, catch + 1)
    require(
        low[transfer].min() > 25 and not table[transfer].any(), "Pour requires two lifted cups"
    )

    # Find both airborne intervals without using command labels. Require the
    # correct hand on every substep, including the impulsive catch.
    active = pads > 0.005
    air, posture = {}, {}
    for i, side in enumerate(SIDES):
        lifted = np.flatnonzero(low[:, i] > 1.0)
        require(
            len(lifted) and lifted[0] < start < catch < lifted[-1], "Missing lift or lowering"
        )
        before = np.flatnonzero(desk[: lifted[0], i] > 0)
        after = np.flatnonzero(desk[lifted[-1] :, i] > 0)
        require(len(before) and len(after) and after[0] < HZ // 2, "Missing desk support")
        # The last supported step can precede separation by a few substeps.
        # Include this unloading interval in the grip check, and require
        # uninterrupted geometric separation from lift-off until set-down.
        up = int(before[-1]) + 1
        clear = int(np.flatnonzero(table[: lifted[0], i])[-1]) + 1
        landed = int(lifted[-1] + after[0])
        airborne = slice(up, landed)
        require(
            up >= HZ // 2
            and desk[: HZ // 2, i].mean() > 0.3
            and not table[clear:landed, i].any()
            and low[airborne, i].min() >= -RIGID_MM
            and (active[airborne, i].sum(axis=1) >= 3).all()
            and touch[airborne, i].all(),
            "Lost airborne grasp on " + side,
        )
        require(
            tilt[landed:, i].max() < 5
            and touch[landed:, i].any()
            and np.linalg.norm(pos[landed, i] - pos[landed - 5, i]) * HZ / 5000 < 0.15,
            "Cup must be set down upright before release",
        )
        air[side] = [up + 1, landed]
        hand = links[:, names.index(side + "_hand_base_link")]
        posture[side] = verify_hand_posture(hand[:, 3:], side)
        held = verify_hand_posture(hand[:, 3:], side, touch[:, i], tool_axes=rot[:, i, :, 2])
        posture[side]["min_web_cos"] = held["min_web_cos"]
        distance = np.linalg.norm((hand[:, :3] - DESK) * 1000 - pos[:, i], axis=1)
        require(distance[-2 * HZ - 1 :].min() > 280, "Hands must withdraw for two seconds")

    rest = slice(-2 * HZ - 1, None)
    require(
        not touch[rest].any()
        and (desk[rest] > 0).all()
        and (floor[rest, 1] > 0).all()
        and tilt[rest].max() < 5
        and low[rest].max() <= RIGID_MM
        and np.linalg.norm(pos[rest, 0, :2] - pos[rest, 1, :2], axis=1).min() > 200,
        "Missing two seconds upright, apart and supported with ball inside receiver",
    )
    # A translation plus the induced norm bound on rotation bounds motion
    # of every scan vertex. Include both endpoints of the two-second window.
    radii = np.array([np.linalg.norm(hull(name), axis=1).max() for name in BODIES])
    drift = np.linalg.norm(pos[rest] - pos[-1], axis=2)
    drift += np.linalg.norm(rot[rest] - rot[-1], axis=(2, 3)) * radii
    require(drift.max() <= RIGID_MM, "Cups or golf ball still moving")
    return {
        "safety": safety,
        "posture": posture,
        "air_steps": air,
        "roll_start_step": start + 1,
        "exit_step": out + 1,
        "receive_step": receive + 1,
        "floor_step": catch + 1,
        "rim_gap_mm": rim,
        "scan_lip_gap_mm": real_gap,
        "min_scan_separation_mm": gap,
        "min_transfer_clearance_mm": float(low[transfer].min()),
        "tilt_at_exit_deg": tilt[out].tolist(),
        "roll_deg": roll,
        "ball_robot_contacts": 0,
        "ball_table_contacts": 0,
        "cup_cup_contacts": 0,
        "min_loaded_digits": active[transfer].sum(axis=2).min(0).tolist(),
        "final_tilt_deg": tilt[-1].tolist(),
        "rest_motion_bound_mm": drift.max(axis=0).tolist(),
        "rest_s": (len(pos[rest]) - 1) / HZ,
    }


def verify_mt(samples, regions, result, ticks):
    """Use unscaled MT depth and pressure from the very same displayed pose."""
    require(
        len(samples) == ticks
        and ticks > 0
        and all(
            row["tick"] == t and row["step"] == t * SUBSTEPS and 0 <= row["matrix_error"] < 2e-6
            for t, row in enumerate(samples, 1)
        ),
        "MT and Viewer out of sync",
    )
    report = {"max_matrix_error": max(row["matrix_error"] for row in samples)}
    steps = np.arange(1, ticks + 1) * SUBSTEPS
    for i, side in enumerate(SIDES):
        require(
            all(s[side]["targets"] == ["/World/Objects/" + BODIES[i]] for s in samples),
            "MT tracking the wrong cup",
        )
        depth = np.asarray([s[side]["depth_mm"] for s in samples])
        channels = np.asarray([s[side]["pressure"] for s in samples])
        labels = np.asarray(regions[side])
        require(
            depth.shape == (ticks, 5)
            and channels.shape == (ticks, 451)
            and labels.shape == (451,)
            and np.isfinite(depth).all()
            and np.isfinite(channels).all()
            and (depth >= 0).all()
            and (channels >= 0).all(),
            "Invalid MT readings",
        )
        pressure = []
        for digit in DIGITS:
            mask = labels == digit + "_tip"
            require(mask.any(), "Missing tip taxels")
            pressure.append(channels[:, mask].max(axis=1))
        pressure = np.column_stack(pressure)
        active = (depth > 0.15) & (pressure > 0)
        begin, end = result["air_steps"][side]
        raised = (steps >= begin) & (steps <= end)
        require(
            raised.any() and np.all(active[raised].sum(axis=1) >= 3),
            "Missing three-finger MT on " + side,
        )
        require(not depth[-1].any() and not channels[-1].any(), "MT active after withdrawal")
        report[side] = {
            "grip_ticks": (np.flatnonzero(raised)[[0, -1]] + 1).tolist(),
            "min_active": int(active[raised].sum(axis=1).min()),
            "peak_depth_mm": depth.max(0).tolist(),
            "peak_pressure": pressure.max(0).tolist(),
        }
    return report
