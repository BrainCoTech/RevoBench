"""Score measured brush-head contact in the moving frame of the 025 mug."""

import numpy as np
from scipy.spatial.transform import Rotation

from .safety import RIGID_MM, require

ORIGIN = np.array([0.0, 0.60, 0.8225])
RATE = 60
SUBSTEPS = 8
MIN_LOAD_N = 0.005
MAX_DRIFT_MM = 20.0
MIN_SWEEP_DEG = 270.0

# The mug origin includes the handle. Fit the axis to the upper wall, where
# the original scan has a cylindrical cavity. Exclude the lip and curved base.
MUG_AXIS_MM = np.array([-11.898, -0.107, 0.0])
RIM_MM = 81.3
MOUTH_RADIUS_MM = 39.7
# The round brush is authored along +Z. Above the moulded collar the
# cylindrical rows and their rounded end have bristles on every side.
TIP_MM = np.array([0.0, 0.0, 205.0])
HANDLE_END_MM = 123.0
HEAD_START_MM = 135.0
HEAD_RADIUS_MM = 18.0
WALL_LOAD_N = 0.02
DIGITS = ("thumb", "index", "middle", "ring", "little")


def _poses(rows):
    poses = np.asarray([r.poses for r in rows], dtype=float)
    require(
        poses.shape == (len(rows), SUBSTEPS, 2, 7)
        and np.isfinite(poses).all()
        and np.allclose(np.linalg.norm(poses[..., 3:], axis=-1), 1, atol=1e-4),
        "Invalid PhysX substep poses",
    )
    p = (poses[..., :3] - ORIGIN) * 1000
    rot = Rotation.from_quat(poses[..., 3:].reshape(-1, 4)).as_matrix()
    rot = rot.reshape(*poses.shape[:3], 3, 3)
    for slot, name in enumerate(("mug", "brush")):
        require(
            np.allclose([r.p[name] for r in rows], p[:, -1, slot], atol=1e-5, rtol=0)
            and np.allclose([r.r[name] for r in rows], rot[:, -1, slot], atol=1e-6, rtol=0),
            "Displayed pose differs from final PhysX substep",
        )
    return p, rot


def _hands(rows, p, rot):
    """Verify contacts by link and collider, including overlaps with zero impulse."""
    measured = np.zeros((len(rows), 2, 5))
    loads = np.zeros_like(measured)
    touched = np.zeros(len(rows), dtype=bool)
    fingers = [[f"{side}_{d}" for d in DIGITS] for side in ("left", "right")]
    tools = ("mug", "brush")
    links = {
        (name + "_DIP_Link", tools[slot]): (slot, j)
        for slot, names in enumerate(fingers)
        for j, name in enumerate(names)
    }
    for i, row in enumerate(rows):
        # Hundreds of contact points may be reported in one control tick.
        # Transform all of them at their own substep, before averaging loads.
        if row.contacts:
            samples = []
            for step, a, b, kind, force, depth, x, y, z in row.contacts:
                if a in tools:
                    a, b = b, a
                require((a, b) in links, "Wrong hand or link")
                require(
                    1 <= step <= SUBSTEPS and kind in ("soft", "rigid"),
                    "Invalid robot contact",
                )
                slot, digit = links[a, b]
                samples.append((step - 1, slot, digit, kind == "soft", force, depth, x, y, z))
            data = np.asarray(samples)
            require(
                np.isfinite(data).all() and (data[:, 4] >= 0).all(),
                "Invalid robot contact",
            )
            step, slot, digit = data[:, :3].astype(int).T
            soft = data[:, 3].astype(bool)
            force = data[:, 4] / SUBSTEPS
            local = np.einsum("nji,nj->ni", rot[i, step, slot], data[:, 6:] - p[i, step, slot])
            handle = local[slot == 1]
            require(
                np.all(
                    (handle[:, 2] >= 0)
                    & (handle[:, 2] <= HANDLE_END_MM)
                    & (np.linalg.norm(handle[:, :2], axis=1) <= 10 + RIGID_MM)
                ),
                "Finger off handle",
            )
            cup = local[slot == 0] - MUG_AXIS_MM
            require(
                np.all(
                    (np.linalg.norm(cup[:, :2], axis=1) >= MOUTH_RADIUS_MM)
                    & (cup[:, 2] >= 0)
                    & (cup[:, 2] <= RIM_MM)
                ),
                "Support finger inside cup",
            )
            np.add.at(loads[i], (slot, digit), force)
            np.add.at(measured[i], (slot[soft], digit[soft]), force[soft])
            touched[i] = True
        pads = [[row.pads.get((f, obj), 0) for f in fingers[j]] for j, obj in enumerate(tools)]
        require(
            np.allclose(pads, measured[i], atol=1e-6, rtol=0),
            "Missing pad contact reports",
        )
        require(
            np.allclose(row.loads[:, :5], loads[i], atol=1e-6, rtol=0),
            "Missing finger loads",
        )
    return measured, loads, touched


def _swept_degrees(azimuth, steps):
    """Union of wall arcs traced under load, without bridging any gap."""
    arcs = []
    for run in np.split(azimuth, np.flatnonzero(np.diff(steps) > 1) + 1):
        # Each run is continuous in the unwrapped cup frame. Map it back
        # onto one circle, splitting at the seam and counting overlaps once.
        length = float(np.ptp(run))
        if length >= 360:
            return 360.0
        start = float(run.min() % 360)
        end = start + length
        arcs.append((start, min(end, 360.0)))
        if end > 360:
            arcs.append((0.0, end - 360))
    coverage = right = 0.0
    for start, end in sorted(arcs):
        coverage += max(0.0, end - max(start, right))
        right = max(right, end)
    return coverage


def _rotation(centroids, poses, tips, steps):
    """Signed angles during loaded contact, seen from above the table.

    Use each substep once. Subtracting the cup translation and removing
    height along its axis avoids credit for lateral drift or tipping.
    """

    def azimuth(vectors):
        return np.rad2deg(np.unwrap(np.arctan2(vectors[:, 1], vectors[:, 0])))

    mug = poses[:, 0]
    radial = centroids.copy()
    radial[:, 2] = 0
    local = azimuth(radial)
    world = azimuth(np.einsum("nij,nj->ni", mug, radial))
    cup = azimuth(mug[:, :, 0])
    orbit = azimuth(tips)
    return {
        "mug_turn_deg": float(cup[-1] - cup[0]),
        "brush_wall_world_turn_deg": float(world[-1] - world[0]),
        "relative_wall_turn_deg": float(local[-1] - local[0]),
        "relative_tip_turn_deg": float(orbit[-1] - orbit[0]),
        "loaded_wall_coverage_deg": _swept_degrees(local, steps),
        "loaded_tip_coverage_deg": _swept_degrees(orbit, steps),
    }


def _coverage(rows, p, rot, axis, tip):
    force = np.zeros((len(rows), 4))
    counts = np.zeros(4, dtype=int)
    contact = np.zeros((len(rows), SUBSTEPS), dtype=int)
    centers = np.zeros((len(rows), SUBSTEPS, 3))
    patches = []
    ticks = []
    for i, row in enumerate(rows):
        points = []
        for step, load, depth, x, y, z, nx, ny, nz in row.wall_contacts:
            require(
                1 <= step <= SUBSTEPS
                and load >= 0
                and depth <= RIGID_MM
                and np.isfinite([load, depth, x, y, z, nx, ny, nz]).all()
                and abs(np.linalg.norm([nx, ny, nz]) - 1) < 1e-3,
                "Invalid brush-mug contact",
            )
            j = step - 1
            pt = np.array([x, y, z])
            head = rot[i, j, 1].T @ (pt - p[i, j, 1])
            require(
                HEAD_START_MM <= head[2] <= TIP_MM[2] + RIGID_MM,
                "Handle touched mug",
            )
            head_radius = np.linalg.norm(head[:2])
            require(head_radius <= HEAD_RADIUS_MM + RIGID_MM, "Contact off brush head")
            wall = rot[i, j, 0].T @ (pt - axis[i, j])
            normal = rot[i, j, 0].T @ [nx, ny, nz]
            radius = np.linalg.norm(wall[:2])
            # A rim touch, contact with the bottom/outer surface, or a
            # proximity report without normal impulse earns no coverage.
            if not (
                load >= WALL_LOAD_N
                and head_radius >= 15
                and 43 <= wall[2] <= 76
                and 35 <= radius <= 40.8
                and wall[:2] @ normal[:2] < -0.5 * radius
                and 0 < tip[i, j, 2] < RIM_MM - 3
                and np.linalg.norm(tip[i, j, :2]) < MOUTH_RADIUS_MM
            ):
                continue
            # The contacting tuft must be on the outward side of the
            # shaft. Spinning at the axis cannot trace an inner-wall arc.
            outward = rot[i, j, 0].T @ rot[i, j, 1, :, :2] @ head[:2]
            require(wall[:2] @ outward[:2] > radius * head_radius / 2, "Off-axis wall contact")
            contact[i, j] += 1
            centers[i, j] += wall
            quadrant = int((np.arctan2(wall[1], wall[0]) % (2 * np.pi)) // (np.pi / 2)) % 4
            force[i, quadrant] += load / SUBSTEPS
            counts[quadrant] += 1
            points.append(wall)
        if points:
            ticks.append(i)
            patches.append(np.mean(points, axis=0))

    require(len(ticks) >= 24, "Insufficient inner-wall contact")
    hits = np.count_nonzero(force > 0, axis=0)
    covered = np.flatnonzero(hits >= 3)
    require(len(covered) >= 3, "Covered fewer than 3/4 fixed quadrants")
    # Count a substep once even if several tufts contact different sectors.
    # Keep every interruption in the report, including finger readjustments.
    steps = np.flatnonzero(contact)
    gaps = np.diff(steps) - 1
    points = np.array(patches)
    span = np.degrees(np.ptp(np.unwrap(np.arctan2(points[:, 1], points[:, 0]))))
    travel = np.linalg.norm(np.diff(points, axis=0), axis=1)
    # In addition to the extent of the contact pattern, require actual tip
    # motion between consecutive loaded frames.
    motion = np.linalg.norm(np.diff(tip[ticks, -1, :2], axis=0), axis=1)
    loaded_motion = motion[np.diff(ticks) == 1].sum()
    require(
        span >= 180 and travel.sum() >= 80 and loaded_motion >= 40,
        "Insufficient wall sweep",
    )
    loaded = contact > 0
    return ticks, {
        **_rotation(centers[loaded] / contact[loaded, None], rot[loaded], tip[loaded], steps),
        "quadrants_covered": len(covered),
        "covered_quadrant_ids": covered.tolist(),
        "quadrant_contact_ticks": hits.tolist(),
        "quadrant_contact_points": counts.tolist(),
        "bristle_contact_substeps": len(steps),
        "bristle_missing_substeps": int(gaps.sum()),
        "bristle_longest_gap_substeps": int(gaps.max()),
        "bristle_loaded_fraction": len(steps) / int(steps[-1] - steps[0] + 1),
        "scrub_start_substep": int(steps[0] + 1),
        "scrub_end_substep": int(steps[-1] + 1),
        "quadrant_impulse_Ns": (force.sum(0) / RATE).tolist(),
        "wall_contact_ticks": len(ticks),
        "wall_missing_ticks": ticks[-1] - ticks[0] + 1 - len(ticks),
        "wall_angular_span_deg": float(span),
        "loaded_tip_travel_mm": float(loaded_motion),
        "wall_peak_force_N": float(force.sum(1).max()),
        "wall_mean_force_N": float(force[ticks].sum(1).mean()),
        "scrub_start_tick": ticks[0] + 1,
        "scrub_end_tick": ticks[-1] + 1,
    }


def measure(rows):
    """Measure the complete motion even if the bristles lost contact briefly."""
    hold = RATE // 2
    require(len(rows) > hold, "Incomplete episode")
    p, rot = _poses(rows)
    axis = p[:, :, 0] + rot[:, :, 0] @ MUG_AXIS_MM
    tip_world = p[:, :, 1] + rot[:, :, 1] @ TIP_MM
    tip = np.einsum("...ji,...j->...i", rot[:, :, 0], tip_world - axis)
    drift = np.linalg.norm(axis[..., :2] - axis[0, 0, :2], axis=-1)
    tilt = np.degrees(np.arccos(np.clip(rot[:, :, 0, 2, 2], -1, 1)))
    require(drift.max() <= MAX_DRIFT_MM, "Mug drift exceeded 20 mm")
    require(tilt.max() <= 10, "Mug tipped")
    pads, loads, touched = _hands(rows, p, rot)

    def force(a, b):
        v = np.array([r.forces.get((a, b), 0) + r.forces.get((b, a), 0) for r in rows])
        require(np.isfinite(v).all() and v.min() >= 0, "Invalid load")
        return v

    require(
        not force("right", "mug").any() and not force("left", "brush").any(),
        "Wrong hand",
    )
    for side, name, j in (("left", "mug", 0), ("right", "brush", 1)):
        require(
            np.allclose(force(side, name), loads[:, j].sum(1), atol=1e-6, rtol=0),
            "Hand loads disagree with contact reports",
        )
    wall_loads = np.array([sum(c[1] for c in r.wall_contacts) / SUBSTEPS for r in rows])
    require(
        np.allclose(force("brush", "mug"), wall_loads, atol=1e-6, rtol=0),
        "Missing brush-mug contact reports",
    )
    ticks, coverage = _coverage(rows, p, rot, axis, tip)
    first, last = ticks[0], ticks[-1]
    # A genuine downward crossing through the opening, followed by an
    # upward crossing after the last scrub. Reject lateral entry and jumps.
    track = tip.reshape(-1, 3)
    radial = np.linalg.norm(track[:, :2], axis=1)
    above = track[:, 2] >= RIM_MM
    crossing = (radial[:-1] < MOUTH_RADIUS_MM) & (radial[1:] < MOUTH_RADIUS_MM)
    down = np.flatnonzero(above[:-1] & ~above[1:] & crossing)
    up = np.flatnonzero(~above[:-1] & above[1:] & crossing)
    require(
        len(down) == 1 and down[0] < SUBSTEPS * first,
        "Brush did not enter through mouth",
    )
    require(len(up) == 1 and up[0] >= SUBSTEPS * last, "Brush did not exit through mouth")
    start, end = int(down[0] // SUBSTEPS), int(up[0] // SUBSTEPS)
    inside = slice(start, end + 1)
    require(
        radial[down[0] + 1 : up[0] + 1].max() <= MOUTH_RADIUS_MM,
        "Brush crossed mug wall",
    )
    require(
        np.linalg.norm(np.diff(track, axis=0), axis=1).max() < 3,
        "Discontinuous brush motion",
    )
    require(
        np.linalg.norm(np.diff(tip[inside, -1], axis=0), axis=1).max() < 15,
        "Discontinuous brush motion in mug",
    )
    pad_count = (pads > MIN_LOAD_N).sum(axis=2)
    brace = (pads[:, 0, 0] > MIN_LOAD_N) & (pad_count[:, 0] >= 2)
    grip = (pads[:, 1, 0] > MIN_LOAD_N) & (pads[:, 1, 1:4].max(1) > MIN_LOAD_N)
    require(brace[inside].all(), "Support hand lost mug brace")
    require(grip[inside].all(), "Scrubbing hand lost opposed grip")
    mug_support, brush_support = force("desk", "mug"), force("desk", "brush")
    require(np.all(mug_support[inside] > 0), "Mug left table")
    require(not brush_support[inside].any(), "Brush touched table during scrubbing")
    before, after = (
        np.flatnonzero(brush_support[:start]),
        np.flatnonzero(brush_support[end + 1 :]),
    )
    require(len(before) and len(after), "Brush must be picked up and put down")
    airborne = slice(before[-1] + 1, end + 1 + after[0])
    require(
        np.all((pads[airborne, 1, 0] > MIN_LOAD_N) & (pads[airborne, 1, 1:].max(1) > MIN_LOAD_N)),
        "Dropped brush",
    )
    clear = int(np.flatnonzero(touched)[-1]) + 1
    require(len(rows) - clear >= hold, "Hands not clear for 0.5 s")
    require(
        np.all(mug_support[clear:] > 0) and np.all(brush_support[clear:] > 0),
        "Objects not settled on table",
    )
    return {
        **coverage,
        "mouth_entry_tick": start + 1,
        "mouth_exit_tick": end + 1,
        "mug_drift_scrub_mm": float(drift[first : last + 1].max()),
        "mug_drift_overall_mm": float(drift.max()),
        "mug_max_tilt_deg": float(tilt.max()),
        "min_loaded_pads_left_right": pad_count[first : last + 1].min(0).tolist(),
        "brace_min_N": float(loads[inside, 0].sum(1).min()),
        "grip_min_N": float(loads[inside, 1].sum(1).min()),
        "finger_peak_N": loads.max(0).tolist(),
        "last_hand_contact_tick": clear,
        "both_clear_seconds": (len(rows) - clear) / RATE,
    }


def check(rows):
    """No phase labels or commanded targets are used to decide success."""
    metrics = measure(rows)
    sweep = metrics["relative_wall_turn_deg"]
    require(abs(sweep) >= MIN_SWEEP_DEG, "Insufficient net rotation around the wall")
    require(
        abs(metrics["brush_wall_world_turn_deg"]) >= 180,
        "Brush held stationary while cup turned",
    )
    require(
        np.sign(sweep) * metrics["relative_tip_turn_deg"] >= MIN_SWEEP_DEG,
        "Brush did not orbit the mug",
    )
    require(
        min(metrics["loaded_wall_coverage_deg"], metrics["loaded_tip_coverage_deg"])
        >= MIN_SWEEP_DEG,
        "Insufficient wall coverage under load",
    )
    return metrics
