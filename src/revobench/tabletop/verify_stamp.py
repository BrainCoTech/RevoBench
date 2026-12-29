"""Check two impressions in the moving notebook frame, using PhysX reports."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .safety import require, verify_hand_posture, verify_motion
from .stamp_ink import COVER, MAX_TILT_DEG, MIN_FORCE_N, RADIUS, Ink

TASK = "proposal_50_stamp_notebook"
MODELS = Path(__file__).parents[1] / "models"
BODIES = ("stamp", "notebook")
DIGITS = ("thumb", "index", "middle", "ring", "little")
MASSES = (0.058, 0.42)
FRICTION = ((0.95, 0.85), (0.9, 0.8))
HZ = 480
SUBSTEPS = 8
REST = 2 * HZ
YAW = -10.0
BASIS = Rotation.from_euler("z", YAW, degrees=True).as_matrix()
ORIGIN = np.array([0.255, 0.47, 0.8225])
# Distances in millimetres. Stamp origin at its sole, book origin under the cover centre.
START = np.array([[0, 0, 0.2], [-166, 0, 0.2]])
TARGETS = np.array([[45, 0], [-45, 0]])


def body_frames(poses):
    """Express either one sample or the full pair of tracks in table coordinates."""
    poses = np.asarray(poses, float)
    pos = (poses[..., :3] - ORIGIN) @ BASIS * 1000
    rot = BASIS.T @ Rotation.from_quat(poses[..., 3:].reshape(-1, 4)).as_matrix().reshape(
        *poses.shape[:-1], 3, 3
    )
    return pos, rot


def page_load(report, pos, rot):
    """Return compressive load on the paper, or None for a different contact."""
    _, a, b, ca, cb, kind, force, _, x, y, z, nx, ny, nz = report
    if {a, b} != set(BODIES) or ca != "scan_0" or cb != "scan_0" or kind != "rigid":
        return None
    point = (np.array([x, y, z]) - ORIGIN) @ BASIS * 1000
    stamp = (point - pos[0]) @ rot[0]
    book = (point - pos[1]) @ rot[1]
    # PhysX normals point into actor 0. Exclude side swipes and the ribbon.
    up = (1 if a == "stamp" else -1) * (np.array([nx, ny, nz]) @ BASIS)
    cosine = up @ rot[1, :, 2]
    if (
        abs(stamp[2]) < 0.8
        and np.linalg.norm(stamp[:2]) <= RADIUS + 0.5
        and abs(book[2] - COVER) < 0.8
        and np.all(np.abs(book[:2]) < [99, 74])
        and cosine > 0.98
        and up @ rot[0, :, 2] > 0.98
    ):
        return force * cosine
    return None


def ink_quality(center, rotation, pressure, page):
    """Compare deposited pixels with one complete die at the measured registration."""
    wet = pressure >= MIN_FORCE_N
    require(wet.any(), "No ink transfer")
    xy = np.median(center[wet, :2], axis=0)
    yaw = np.median(np.arctan2(rotation[wet, 1, 0], rotation[wet, 0, 0]))
    reference = Ink()
    reference.transfer([*xy, COVER], Rotation.from_euler("z", yaw).as_matrix(), MIN_FORCE_N)
    printed = Ink()
    for i in np.flatnonzero(wet):
        printed.transfer(center[i], rotation[i], pressure[i])
    overlap = np.minimum(reference.mask, printed.mask).sum()
    area = reference.mask.sum()
    coverage = float(overlap / area)
    ghost = float((printed.mask.sum() - overlap) / area)
    require(coverage >= 0.95, "Incomplete ink coverage")
    require(ghost <= 0.08, "Ghost or smudged double imprint")
    np.maximum(page.mask, printed.mask, out=page.mask)
    return {
        "ink_coverage": coverage,
        "ghost_ratio": ghost,
        "ink_pixels": int(np.count_nonzero(printed.mask)),
        "ink_steps": int(wet.sum()),
        "center_mm": xy.tolist(),
        "yaw_deg": float(np.degrees(yaw)),
    }


def impressions(local, rotation, pressure, live_ink=None):
    """Segment only continuous compressive contact. No labels or planned times."""
    from scipy.spatial.distance import pdist

    active = np.flatnonzero(pressure > 0)
    groups = np.split(active, np.flatnonzero(np.diff(active) != 1) + 1)
    require(len(groups) == 2, "Expected two continuous impressions")
    # A 30 mm radius disk encloses the entire scanned face. Its lowest
    # projected point bounds the clearance even when the wrist pitches.
    gap = local[:, 2] - COVER - RADIUS * np.linalg.norm(rotation[:, 2, :2], axis=1)
    first, second = groups
    separation = gap[first[-1] + 1 : second[0]]
    require(len(separation) and separation.max() >= 20, "No clear separation")
    # The face must be clear for the traverse, not just at a single apex.
    between = np.arange(first[-1] + 1, second[0])
    crossing = between[np.abs(local[between, 0]) < 30]
    require(len(crossing) and gap[crossing].min() >= 15, "Dragging across the cover")

    events = []
    page = Ink()
    for target, span in zip(TARGETS, groups, strict=True):
        seconds = len(span) / HZ
        require(0.3 <= seconds <= 0.8, "Contact duration outside 0.3–0.8 s")
        require(pressure[span].mean() > MIN_FORCE_N, "No sustained press")
        center = local[span]
        r = rotation[span]
        xy = np.linalg.norm(center[:, :2] - target, axis=1)
        error = np.linalg.norm(center - [*target, COVER], axis=1)
        yaw = np.abs(np.degrees(np.arctan2(r[:, 1, 0], r[:, 0, 0])))
        tilt = np.degrees(np.arccos(r[:, 2, 2].clip(-1, 1)))
        require(error.max() <= 5, "Impression more than 5 mm from target")
        require(yaw.max() <= 10, "Yaw error exceeds 10 degrees")
        require(tilt.max() <= MAX_TILT_DEG and np.abs(gap[span]).max() < 1, "Face not flat on paper")
        # Bound the lateral travel of every point of the sole, including
        # rotation about its centre, over every pair of samples in this press.
        slip = pdist(center[:, :2]).max()
        rim = RADIUS * pdist(r[:, :2, :2].reshape(len(span), 4)).max()
        require(slip + rim <= 2, "Lateral slip exceeds 2 mm")
        # Check the final approach and initial withdrawal over 3 mm of
        # vertical travel, relative to the moving cover.
        excursions = []
        for edge, direction in ((span[0], -1), (span[-1], 1)):
            path = local[edge::direction]
            raised = np.flatnonzero(path[:, 2] >= path[0, 2] + 3)
            require(len(raised), "Missing vertical approach or withdrawal")
            delta = path[: raised[0] + 1, :2] - path[0, :2]
            excursions.append(float(np.linalg.norm(delta, axis=1).max()))
        require(max(excursions) <= 2, "Nonvertical approach or withdrawal")
        ink = ink_quality(center, r, pressure[span], page)
        events.append(
            {
                **ink,
                "center_offset_mm": float(np.linalg.norm(ink["center_mm"] - target)),
                "steps": [int(span[0] + 1), int(span[-1] + 1)],
                "target_mm": target.tolist(),
                "duration_s": seconds,
                "xy_max_mm": float(xy.max()),
                "error_max_mm": float(error.max()),
                "yaw_max_deg": float(yaw.max()),
                "tilt_max_deg": float(tilt.max()),
                "slip_mm": float(slip),
                "sole_slip_bound_mm": float(slip + rim),
                "approach_and_lift_xy_mm": excursions,
                "mean_normal_N": float(pressure[span].mean()),
            }
        )
    if live_ink is not None:
        require(np.array_equal(page.mask, live_ink), "Viewer ink differs from contact evidence")
    return {
        "impressions": events,
        "separation_mm": float(separation.max()),
        "traverse_clearance_mm": float(gap[crossing].min()),
    }


def contact_forces(contacts, pos, rot, names):
    """Classify measured pairs, with shape and contact point in both body frames."""
    from collections import defaultdict

    n = len(pos)
    pairs = defaultdict(float)
    robot = set(names)
    pads = [f"right_{d}_DIP_Link" for d in DIGITS]
    forces = np.zeros((n, 5))
    desk = np.zeros((n, 2))
    press = np.zeros(n)
    touching = np.zeros(n, bool)
    for report in contacts:
        step, a, b, ca, cb, kind, force, depth, x, y, z, nx, ny, nz = report
        require(
            1 <= step <= n
            and np.isfinite([force, depth, x, y, z, nx, ny, nz]).all()
            and force >= 0
            and abs(nx * nx + ny * ny + nz * nz - 1) < 0.001,
            "Invalid contact report",
        )
        t = step - 1
        pairs[a, b, kind] = max(pairs[a, b, kind], depth)
        if "desk" in (a, b):
            body = b if a == "desk" else a
            require(body in BODIES and kind == "rigid", "Unexpected desk contact")
            desk[t, BODIES.index(body)] += force * abs(nz)
            continue
        require("stamp" in (a, b), "Unexpected contact away from stamp")
        other, sole = (b, ca) if a == "stamp" else (a, cb)
        if other in robot:
            point = (np.array([x, y, z]) - ORIGIN) @ BASIS * 1000
            stamp = (point - pos[t, 0]) @ rot[t, 0]
            require(
                other in pads
                and kind == "soft"
                and sole in ("scan_4", "scan_5")
                and 55 < stamp[2] < 95,
                "Only right fingertip pads may touch the wooden knob",
            )
            touching[t] = True
            forces[t, pads.index(other)] += force
        else:
            load = page_load(report, pos[t], rot[t])
            require(load is not None, "Contact outside the sole or paper")
            press[t] += load
    return pairs, forces, desk, press, touching


def verify(*, poses, links, names, contacts, masses, materials, plan_ticks, steps, live_ink=None):
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    expected = {
        p.GetName()
        for p in stage.GetPrimAtPath("/revotron_bimanual").GetChildren()
        if p.GetAttribute("physxContactReport:threshold").Get() == 0
    }
    require(
        steps == plan_ticks * SUBSTEPS
        and steps > REST + HZ
        and len(names) == 66
        and set(names) == expected,
        "Incomplete 480 Hz trace",
    )
    poses, links = np.asarray(poses, float), np.asarray(links, float)
    for arr, count in ((poses, 2), (links, 66)):
        require(
            arr.shape == (steps, count, 7)
            and np.isfinite(arr).all()
            and np.allclose(np.linalg.norm(arr[:, :, 3:], axis=2), 1, atol=1e-5),
            "Invalid pose trace",
        )
    require(np.allclose(masses, MASSES), "Unexpected masses")
    for actual, friction in zip(materials, FRICTION, strict=True):
        require(
            np.shape(actual) == (1, 3) and np.allclose(actual, [[*friction, 0]]),
            "Unexpected friction or restitution",
        )
    pos, rot = body_frames(poses)
    require(np.linalg.norm(pos[0] - START, axis=1).max() < 1, "Unexpected initial poses")
    require(np.linalg.norm(np.diff(pos, axis=0), axis=2).max() < 2, "Discontinuous motion")
    require(np.linalg.norm(np.diff(rot, axis=0), axis=(2, 3)).max() < 0.05, "Rotation jump")
    require(rot[:, 0, 2, 2].min() > np.cos(np.deg2rad(10)), "Stamp tipped")
    drift = np.linalg.norm(pos[:, 1] - START[1], axis=1)
    require(drift.max() <= 10, "Notebook moved over 10 mm")
    pairs, fingers, desk, press, touching = contact_forces(contacts, pos, rot, names)
    elbow = links[:, [names.index("Link4_L"), names.index("Link4_R")], 2].max()
    safety = verify_motion(elbow, pairs, set(names))

    local = np.einsum("ni,nij->nj", pos[:, 0] - pos[:, 1], rot[:, 1])
    relative = rot[:, 1].transpose(0, 2, 1) @ rot[:, 0]
    marks = impressions(local, relative, press, live_ink)
    require(np.all(desk[HZ // 4 : HZ // 2].mean(0) > 0.3), "Missing initial support")
    require(np.all(desk[-REST:] > 0.05), "Missing free table support")
    require(not touching[-REST:].any(), "Hand did not release")
    # Derive the entire carry window from takeoff and landing on the desk.
    start, end = np.flatnonzero(press)[[0, -1]]
    support = np.flatnonzero(desk[:, 0] > 0)
    require(support[0] < start and support[-1] > end, "Incomplete transfer")
    takeoff = support[support < start][-1] + 1
    landing = support[support > end][0]
    held = (np.arange(steps) >= takeoff) & (np.arange(steps) < landing)
    require(not desk[held, 0].any(), "Interrupted carry")
    active = fingers > 0.005
    tripod = active[:, 0] & (active.sum(1) >= 3)
    require(tripod[held].all(), "Lost tripod grasp")
    close, release = np.flatnonzero(tripod)[[0, -1]]
    require(tripod[close : release + 1].all(), "Interrupted tripod grasp")
    require(
        pos[takeoff:start, 0, 2].max() > COVER + 20 and pos[end:landing, 0, 2].max() > COVER + 20,
        "Insufficient lift before or after stamping",
    )
    palm = links[:, names.index("right_hand_base_link")]
    left = links[:, names.index("left_hand_base_link")]
    require(np.linalg.norm(left[:, :3] - left[0, :3], axis=1).max() < 0.005, "Left hand moved")
    require(np.linalg.norm(palm[-REST:, :3] - palm[0, :3], axis=1).max() < 0.005, "Arm not home")
    verify_hand_posture(palm[:, 3:], "right")
    posture = verify_hand_posture(
        palm[:, 3:],
        "right",
        held,
        min_down=0.8,
        tool_axes=np.broadcast_to(-BASIS[:, 0], (steps, 3)),
        min_web_cos=0.9,
    )
    offset = np.linalg.norm(pos[-REST:, 0, :2], axis=1).max()
    require(offset < 5 and np.abs(pos[-REST:, 0, 2]).max() < 0.5, "Return to start")
    # A 100 mm sphere encloses the seal. Bound drift of every vertex during free rest.
    movement = np.linalg.norm(pos[-REST:, 0] - pos[-1, 0], axis=1)
    movement += 100 * np.linalg.norm(rot[-REST:, 0] - rot[-1, 0], axis=(1, 2))
    require(movement.max() < 0.5, "Stamp did not settle")
    return {
        **marks,
        "lift_steps": [int(takeoff + 1), int(landing)],
        "grasp_steps": [int(close + 1), int(release + 1)],
        "min_pad_count": int(active[held].sum(1).min()),
        "min_pad_load_N": fingers[held].min(0).tolist(),
        "notebook_drift_mm": float(drift.max()),
        "return_error_mm": float(offset),
        "rest_seconds": REST / HZ,
        "rest_drift_bound_mm": float(movement.max()),
        "posture": posture,
        "safety": safety,
    }


def verify_mt(samples, regions, result, ticks):
    """Audit unscaled MT depth and 451-channel pressure on every control tick."""
    require(
        len(samples) == ticks
        and all(
            row["tick"] == i
            and row["step"] == i * SUBSTEPS
            and row["sensor_ticks"] == [i, i]
            and 0 <= row["matrix_error"] < 2e-6
            and 0 <= row["surface_error_mm"] < 0.001
            for i, row in enumerate(samples, 1)
        ),
        "MT and Viewer out of sync",
    )
    for side in ("left", "right"):
        require(
            all(row[side]["targets"] == ["/World/Objects/stamp"] for row in samples),
            "Wrong MT target",
        )
        depth, pressure, marker = (
            np.array([row[side][key] for row in samples])
            for key in ("depth_mm", "pressure", "marker_mm")
        )
        require(
            depth.shape == marker.shape == (ticks, 5)
            and pressure.shape == (ticks, 451)
            and all(np.isfinite(arr).all() and arr.min() >= 0 for arr in (depth, pressure, marker)),
            "Invalid MT evidence",
        )
        if side == "left":
            require(not depth.any() and not pressure.any(), "Unexpected left contact")
    labels = np.asarray(regions["right"])
    tips = []
    for digit in DIGITS:
        mask = labels == digit + "_tip"
        require(mask.shape == (451,) and mask.any(), "Missing fingertip pressure region")
        tips.append(pressure[:, mask].max(1))
    tips = np.column_stack(tips)
    # Bracket the whole measured three-pad grasp, including closure on the
    # desk and the period after set-down, with the adjacent MT samples.
    start, end = result["grasp_steps"]
    lift, land = result["lift_steps"]
    first = start // SUBSTEPS
    last = (end + SUBSTEPS - 1) // SUBSTEPS
    require(1 <= first < last <= ticks and start <= lift < land <= end, "Invalid grip window")
    held = slice(first - 1, last)
    active = (depth[held] > 0.15) & (tips[held] > 0) & (marker[held] > 0)
    require(active[:, 0].all() and np.all(active.sum(1) >= 3), "Lost multi-finger MT contact")
    require(not depth[-1].any() and not pressure[-1].any(), "MT still active at rest")
    return {
        "grip_ticks": [first, last],
        "lag_ticks": 0,
        "min_digits": int(active.sum(1).min()),
        "min_depth_mm": depth[held].min(0).tolist(),
        "min_marker_mm": marker[held].min(0).tolist(),
        "min_tip_pressure": tips[held].min(0).tolist(),
        "peak_depth_mm": depth.max(0).tolist(),
        "max_matrix_error": max(row["matrix_error"] for row in samples),
        "max_surface_error_mm": max(row["surface_error_mm"] for row in samples),
    }
