"""Audit the two free scans and measured contact locations in the cap frame."""

from collections import defaultdict
from functools import lru_cache
from math import isfinite
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

from .safety import RIGID_MM, require, verify_hand_posture, verify_motion

TASK = "proposal_40_hat_brim"
MODELS = Path(__file__).parents[1] / "models"
BODIES = ("cap", "notebook")
MASSES = (0.080, 0.225)
MATERIALS = ((0.95, 0.85, 0.0), (0.50, 0.40, 0.0))
DIGITS = ("thumb", "index", "middle", "ring", "little")
SIDES = ("left", "right")
HZ = 480
SUBSTEPS = 8
DESK = np.array([0, 0, 0.8225])
SCALE = 8.75  # millimetres per cap scan unit


@lru_cache
def geometry():
    """Use every extreme point of the scans for support and separation tests."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / f"{TASK}.usdc"))
    initial, hulls = [], []
    for name in BODIES:
        root = stage.GetPrimAtPath("/World/Objects/" + name)
        frame = np.array(root.GetAttribute("xformOp:transform").Get()).T
        frame[:3, 3] = (frame[:3, 3] - DESK) * 1000
        initial.append(frame)
        vertices = (
            np.vstack(
                [np.asarray(p.GetAttribute("points").Get(), float) for p in root.GetChildren()]
            )
            * 1000
        )
        hulls.append(vertices[ConvexHull(vertices).vertices])
        if name == "cap":
            surface = cKDTree(vertices)
    return np.stack(initial), hulls, surface


@lru_cache
def reporting_names():
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    return frozenset(
        p.GetName()
        for p in stage.GetPrimAtPath("/revotron_bimanual").GetChildren()
        if p.GetAttribute("physxContactReport:threshold").Get() == 0
    )


def angle(cosine):
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def check_scans(pos, rot):
    initial, (cap, book), _ = geometry()
    # A separating axis in the desktop plane proves disjoint footprints even
    # if a raised corner or visor extends beyond the object's centre.
    gap, low = np.empty((2, len(pos)))
    moved = 0.0
    reference = book @ initial[1, :3, :3].T + initial[1, :3, 3]
    for k in range(0, len(pos), 256):
        s = slice(k, k + 256)
        current = book @ rot[s, 1].transpose(0, 2, 1) + pos[s, 1, None]
        moved = max(moved, np.linalg.norm(current - reference, axis=2).max())
        gap[s] = (rot[s, 0, 0] @ cap.T).min(1) + pos[s, 0, 0] - current[:, :, 0].max(1)
        low[s] = (rot[s, 0, 2] @ cap.T).min(1) + pos[s, 0, 2]
    require(gap.min() > 0, "Cap footprint overlaps notebook")
    require(moved <= RIGID_MM, "Notebook moved")
    require(low.min() >= -RIGID_MM, "Cap mesh below table")
    require(
        np.linalg.norm(pos[0, 0] - initial[0, :3, 3]) < 1
        and np.allclose(rot[0, 0], initial[0, :3, :3], atol=0.01)
        and abs(low[0]) <= RIGID_MM,
        "Cap must start on its side on the desk",
    )
    upright = angle(rot[:, 0, 2, 2])
    heading = angle(rot[:, 0, 1, 1])
    require(75 <= upright[0] <= 115, "Wrong initial tilt")
    require(
        np.linalg.norm(np.diff(pos[:, 0], axis=0), axis=1).max() < 1.0
        and np.linalg.norm(np.diff(rot[:, 0], axis=0), axis=(1, 2)).max() < 0.018,
        "Discontinuous cap motion",
    )
    final = cap @ rot[-1, 0].T + pos[-1, 0]
    drift = 0.0
    for k in range(len(pos) - HZ - 1, len(pos), 64):
        s = slice(k, k + 64)
        points = cap @ rot[s, 0].transpose(0, 2, 1) + pos[s, 0, None]
        drift = max(drift, np.linalg.norm(points - final, axis=2).max())
    require(drift <= RIGID_MM, "Cap not stationary for one second")
    return (
        low,
        upright,
        heading,
        {
            "initial_tilt_deg": float(upright[0]),
            "upright_deg": float(upright[-1]),
            "heading_deg": float(heading[-1]),
            "max_lift_mm": float(low.max()),
            "min_height_mm": float(low.min()),
            "notebook_max_displacement_mm": float(moved),
            "min_footprint_gap_mm": float(gap.min()),
            "settled_motion_mm": float(drift),
        },
    )


def check_regions(local, hand, digit):
    """Conservative patches on the curved visor and exterior crown panels."""
    x, y, z = (local / SCALE).T
    visor = (y < -5.25) & (z < 3.35) & (np.abs(x) < 6.6)
    crown = (z > 3.65) & np.where(digit == 0, y < 0, y > 0)
    require(visor[hand == 0].all(), "Left hand outside the visor")
    require(crown[hand == 1].all(), "Right hand outside the crown")
    require(geometry()[2].query(local)[0].max() < 3.0, "Contact off the scanned surface")


def verify(*, poses, links, names, contacts, masses, materials, plan_ticks, steps):
    poses, links = np.asarray(poses, float), np.asarray(links, float)
    require(
        steps == plan_ticks * SUBSTEPS
        and steps >= 2 * HZ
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
    for actual, wanted in zip(materials, MATERIALS, strict=True):
        require(
            len(actual) and np.shape(actual) == (len(actual), 3) and np.allclose(actual, wanted),
            "Unexpected friction or restitution",
        )
    pos = (poses[:, :, :3] - DESK) * 1000
    rot = Rotation.from_quat(poses[:, :, 3:].reshape(-1, 4)).as_matrix().reshape(steps, 2, 3, 3)
    low, upright, heading, metrics = check_scans(pos, rot)
    return {**metrics, **handover(contacts, list(names), links, pos, rot, low, upright, heading)}


def contact_history(contacts, names, links, pos, rot):
    n = len(links)
    pads = {
        f"{side}_{digit}_DIP_Link": (i, j)
        for i, side in enumerate(SIDES)
        for j, digit in enumerate(DIGITS)
    }
    robot = set(names)
    actors = robot.union(BODIES, {"desk"})
    pairs = defaultdict(float)
    desk = np.zeros((n, 2))
    cap_on_desk = np.zeros(n, bool)
    touch = np.zeros((n, 2), bool)
    forces = np.zeros((n, 2, 5))
    hits = []
    slots = {name: names.index(name) for name in pads}
    for step, a, b, kind, force, depth, x, y, z in contacts:
        require(
            1 <= step <= n
            and step == int(step)
            and force >= 0
            and all(map(isfinite, (force, depth, x, y, z)))
            and a in actors
            and b in actors
            and a != b
            and kind in ("rigid", "soft"),
            "Invalid contact",
        )
        t = int(step) - 1
        pairs[a, b, kind] = max(pairs[a, b, kind], depth)
        if "desk" in (a, b):
            other = b if a == "desk" else a
            if other in BODIES:
                require(kind == "rigid", "Unexpected soft desk support")
                desk[t, BODIES.index(other)] += force
                if other == "cap":
                    cap_on_desk[t] = True
        elif "notebook" in (a, b):
            raise RuntimeError("Contact with notebook")
        elif "cap" in (a, b):
            other = b if a == "cap" else a
            require(other in pads, "Only fingertips may contact the cap")
            side, digit = pads[other]
            touch[t, side] = True
            hits.append((t, side, digit, slots[other], x, y, z))
            if kind == "soft":
                forces[t, side, digit] += force

    elbow = links[:, [names.index("Link4_L"), names.index("Link4_R")], 2].max()
    safety = verify_motion(elbow, pairs, robot)
    require(
        hits and np.isfinite(forces).all() and np.isfinite(desk).all(), "Missing contact evidence"
    )
    hits = np.asarray(hits)
    t, side, digit, slot = hits[:, :4].astype(int).T
    world = hits[:, 4:]
    offset = links[t, slot, :3] - world
    require(np.linalg.norm(offset, axis=1).max() < 0.040, "Contact off fingertip")
    relative = (world - DESK) * 1000 - pos[t, 0]
    local = np.einsum("ij,ijk->ik", relative, rot[t, 0])
    check_regions(local, side, digit)
    # The DIP joints must straddle the bill along local Z and wrap the crown
    # from outside along local Y. A point on a panel alone cannot prove this.
    axis = np.where(side == 0, 2, 1)
    distance = np.einsum("ij,ij->i", offset, rot[t, 0, :, axis])
    require(np.all(np.where(digit == 0, -distance, distance) > 0), "Wrong side of cap surface")
    active = forces > 0.005
    support = active[:, :, 0] & (active.sum(2) >= 3)
    return desk, cap_on_desk, touch, support, safety


def sequence(desk, touch, support, low, upright, heading):
    """Find the event times from contact forces, independently of action names."""
    raised = np.flatnonzero(low > 1.0)
    require(len(raised) and low.max() > 30, "Missing lift")
    lift = int(raised[0])
    require(lift > HZ // 4 and desk[:lift, 0].mean() > 0.2, "Missing initial desk support")
    right = np.flatnonzero(touch[:, 1])
    left = np.flatnonzero(touch[:, 0])
    require(
        len(left)
        and len(right)
        and left[0] < lift < right[0]
        and support[lift : right[0], 0].all()
        and low[right[0]] > 20,
        "Missing independent visor lift",
    )
    landings = np.flatnonzero(desk[lift:, 0] > 0)
    require(len(landings), "Cap never landed")
    land = lift + int(landings[0])
    release = int(left[-1]) + 1
    require(release < land and low[lift:land].min() > 0, "Cap returned to desk during transfer")
    require(support[lift:land].any(1).all(), "Lost grasp in flight")
    both = support.all(1) & (low > 20)
    runs = np.flatnonzero(np.diff(np.r_[False, both, False])).reshape(-1, 2)
    require(len(runs), "Missing airborne handover")
    start, end = map(int, runs[np.argmax(runs[:, 1] - runs[:, 0])])
    require(
        lift < start < end <= release
        and end - start >= HZ // 5
        and support[lift:end, 0].all()
        and support[start:land, 1].all(),
        "Incomplete airborne handover",
    )
    require(
        upright[lift:release].min() >= 60
        and low[release] > 20
        and land - release >= HZ // 2
        and support[release:land, 1].all(),
        "Crown hand must turn the cap alone",
    )
    require(upright[land:].max() <= 15, "Cap opening not down")
    require(heading[land:].max() <= 15, "Visor not forward")
    rest = slice(-HZ - 1, None)
    require(
        land < len(low) - HZ
        and not touch[rest].any()
        and np.all(desk[rest] > 0)
        and low[rest].max() <= RIGID_MM,
        "Missing one second of hands-free desk support",
    )
    require(np.all(desk[land:, 0] > 0), "Cap lost desk support after landing")
    return {
        "lift_step": lift + 1,
        "handover_steps": [start + 1, end],
        "overlap_s": (end - start) / HZ,
        "min_transfer_clearance_mm": float(low[start:release].min()),
        "right_only_step": release + 1,
        "right_only_turn_deg": float(upright[release] - upright[land]),
        "landing_step": land + 1,
        "settled_s": (len(low) - 1 - max(land, int(right[-1]) + 1)) / HZ,
    }


def handover(contacts, names, links, pos, rot, low, upright, heading):
    desk, cap_on_desk, touch, support, safety = contact_history(contacts, names, links, pos, rot)
    events = sequence(desk, touch, support, low, upright, heading)
    land = events["landing_step"] - 1
    require(not cap_on_desk[events["lift_step"] - 1 : land].any(), "Cap touched desk in flight")
    speed = np.linalg.norm(pos[land, 0] - pos[land - 5, 0]) * HZ / 5000
    require(speed < 0.15, "Hard landing")
    posture = {}
    for i, side in enumerate(SIDES):
        palm = links[:, names.index(side + "_hand_base_link")]
        posture[side] = verify_hand_posture(palm[:, 3:], side)
        distance = np.linalg.norm((palm[:, :3] - DESK) * 1000 - pos[:, 0], axis=1)
        require(distance[-1] > 280, "Hand did not withdraw")
        if side == "left":
            # Palm-down alone still allows the thumb and little finger to swap
            # heights. Check the measured little-to-index axis at every substep.
            web = -Rotation.from_quat(palm[:, 3:]).as_matrix()[:, :, 1]
            first, last = np.flatnonzero(touch[:, 0])[[0, -1]]
            pinch_z = web[first : last + 1, 2]
            require(np.all(web[:, 2] >= 0), "Left thumb web points down")
            require(np.all(pinch_z >= 0.2), "Left thumb web too low during visor pinch")
            posture[side].update(
                web_z_range=[float(web[:, 2].min()), float(web[:, 2].max())],
                pinch_web_z_range=[float(pinch_z.min()), float(pinch_z.max())],
            )
            turn = np.flatnonzero(upright < 60)[0]
            require(distance[turn] > 250, "Visor hand still near cap during turn")
    return {"safety": safety, "posture": posture, "landing_speed_m_s": float(speed), **events}


def verify_mt(samples, regions, result, ticks):
    """Audit the actual unscaled MT readings at each displayed 60 Hz pose."""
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
    air = (steps >= result["lift_step"]) & (steps < result["landing_step"])
    begin, end = result["handover_steps"]
    # Require a continuous common hold within the independently measured
    # PhysX overlap. The pressure and optical thresholds can cross at different times.
    live = []
    for side in SIDES:
        require(
            all(s[side]["targets"] == ["/World/Objects/cap"] for s in samples),
            "MT must track the cap on both hands",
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
        live.append(active[:, 0] & (active.sum(1) >= 3))
        require(not depth[-1].any() and not pressure[-1].any(), "MT still active after withdrawal")
        report[side] = {
            "peak_depth_mm": depth.max(0).tolist(),
            "peak_pressure": pressure.max(0).tolist(),
        }

    left, right = live
    both = left & right & air & (steps >= begin) & (steps <= end)
    runs = np.flatnonzero(np.diff(np.r_[False, both, False])).reshape(-1, 2)
    require(len(runs), "No simultaneous MT")
    first, after = map(int, runs[np.argmax(runs[:, 1] - runs[:, 0])])
    require(after - first >= 12, "Insufficient simultaneous MT")
    for side, valid, held in [
        ("left", left, air & (steps <= steps[after - 1])),
        ("right", right, air & (steps >= steps[first])),
    ]:
        require(held.any() and valid[held].all(), "Lost three-finger MT on " + side)
        report[side]["grip_ticks"] = (np.flatnonzero(held)[[0, -1]] + 1).tolist()
    report["overlap_ticks"] = [first + 1, after]
    return report
