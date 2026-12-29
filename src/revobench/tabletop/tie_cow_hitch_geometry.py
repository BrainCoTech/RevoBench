"""Spatial tests for a continuous, oriented, 60-link rope in the bar frame.

Each capsule axis is a material segment.  Only consecutive links share a
pivot.  Self-contact is evaluated on every other pair, including i and i+2.
All calculations below use metres, even when the report displays mm.
"""

from math import pi, tan

import numpy as np
from scipy.spatial.transform import Rotation

from .safety import RIGID_MM, require

N = 60
HALF = N // 2
DIAMETER = 0.010
RADIUS = DIAMETER / 2
BAR_RADIUS = 0.014
BAR_HALF = 0.195
PITCH = 2 * (BAR_RADIUS + RADIUS + 0.00030) * tan(pi / 10)
CENTRE = np.array([0.0, 0.41, 1.1625])
AXES = Rotation.from_euler("z", 98.0, degrees=True).as_matrix()
TOL = RIGID_MM * 0.001
BAR_A = np.array([-BAR_HALF, 0.0, 0.0])
BAR_B = -BAR_A


def norm(x):
    return np.linalg.norm(x, axis=-1)


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def segment_distance(a, b, c, d):
    """Exact finite-axis distance with clamping, including parallel axes."""
    x, y, z = b - a, d - c, a - c
    xx, yy, xy, xz, yz = dot(x, x), dot(y, y), dot(x, y), dot(x, z), dot(y, z)
    det = xx * yy - xy * xy
    s = np.divide(xy * yz - yy * xz, det, out=np.zeros_like(det), where=det > 1.0e-12 * xx * yy)
    t = np.clip((xy * np.clip(s, 0.0, 1.0) + yz) / yy, 0.0, 1.0)
    s = np.clip((xy * t - xz) / xx, 0.0, 1.0)
    return norm(z + s[..., None] * x - t[..., None] * y)


def axes(poses):
    """Recover both finite endpoints before averaging any joint errors."""
    r = Rotation.from_quat(poses[..., 3:].reshape(-1, 4)).as_matrix()
    half = 0.5 * PITCH * r[:, :, 0].reshape(*poses.shape[:-1], 3) @ AXES
    c = (poses[..., :3] - CENTRE) @ AXES
    return c - half, c + half


def centreline(a, b):
    return np.concatenate([a[:, :1], 0.5 * (b[:, :-1] + a[:, 1:]), b[:, -1:]], axis=1)


def check_geometry(a, b):
    """Audit all solver samples and bound the motion between samples.

    Two points anywhere on the axes cannot exchange sides without the axes
    meeting.  The farther endpoint bounds the motion of every convex
    combination of endpoints during a linear sweep.  Compare twice this
    travel with the smallest centreline separation, once for a static bar.
    """
    require(
        a.shape == b.shape
        and a.ndim == 3
        and a.shape[1:] == (N, 3)
        and len(a) > 1
        and np.isfinite(a).all()
        and np.isfinite(b).all(),
        "Incomplete capsule history",
    )
    require(np.allclose(norm(b - a), PITCH, atol=1.0e-7), "Invalid rope segment length")
    seam = norm(b[:, :-1] - a[:, 1:]).max()
    require(seam <= TOL, "Separated rope joint")
    chord = dot(b[:, :-1] - a[:, :-1], b[:, 1:] - a[:, 1:]) / PITCH**2
    bend = np.degrees(np.arccos(chord.min().clip(-1.0, 1.0)))
    require(bend < 125.0, "Adjacent links doubled back")
    rod_clearance = segment_distance(a, b, BAR_A, BAR_B).min()
    require(rod_clearance >= RADIUS + BAR_RADIUS - TOL, "Rope penetrated the bar")
    # Even the widest feet and the bronze flanges fit inside the outer
    # 39 mm on either side of the span. All rope axes must stay inside.
    for p in (a, b):
        require(
            abs(p[..., 0]).max() < BAR_HALF - 0.039 - RADIUS
            and p[..., 2].min() + CENTRE[2] > 0.8225 + RADIUS,
            "Rope reached a post or the table",
        )
    ia, ib = np.triu_indices(N, 2)
    closest = np.inf
    for k in range(0, len(a), 128):
        m = (a[k : k + 128] + b[k : k + 128]) * 0.5
        # Centres > 2 pitches apart imply a gap between axes of at least
        # one pitch. Always include the complete second-neighbour band.
        delta = m[:, ia] - m[:, ib]
        row, col = np.where(dot(delta, delta) <= (2.001 * PITCH) ** 2)
        row += k
        i, j = ia[col], ib[col]
        gap = segment_distance(a[row, i], b[row, i], a[row, j], b[row, j])
        closest = min(closest, gap.min(initial=PITCH))
    require(closest >= DIAMETER - TOL, "Non-adjacent rope penetration")
    motion = max(norm(np.diff(p, axis=0)).max() for p in (a, b))
    require(2 * motion < closest and motion < rod_clearance, "Unresolved inter-step sweep")
    return {
        "max_pivot_gap_mm": 1000 * seam,
        "max_bend_deg": bend,
        "max_self_overlap_mm": 1000 * max(0.0, DIAMETER - closest),
        "max_bar_overlap_mm": 1000 * max(0.0, RADIUS + BAR_RADIUS - rod_clearance),
        "max_step_mm": 1000 * motion,
        "min_axis_separation_mm": 1000 * closest,
        "max_sweep_mm": 2000 * motion,
        "sweep_margin_mm": 1000 * (closest - 2 * motion),
    }


def _intersections(p):
    """Return signed intersection count and distances from the free ends.

    Intersect each directed tail polyline against a triangulated moving
    membrane, terminated at the two actual outgoing shoulders on the bar.
    Recompute after every native fetch, including all unloaded samples.
    """
    steps = len(p)
    h = p.shape[1] // 2
    arms = np.stack((p[:, : h + 1], p[:, ::-1][:, : h + 1]), axis=1)
    rows, sides = np.indices((steps, 2))
    z = arms[..., 2]
    exit_mask = (z[:, :, :-1] >= 0) & (z[:, :, 1:] < 0) & (arms[:, :, :-1, 1] > 0)
    entry_mask = (z[:, :, :-1] < 0) & (z[:, :, 1:] >= 0) & (arms[:, :, 1:, 1] < 0)
    valid = (exit_mask.sum(axis=-1) == 1) & (entry_mask.sum(axis=-1) == 1)
    exit_idx = np.argmax(exit_mask, axis=-1)
    entry_idx = np.argmax(entry_mask, axis=-1)
    valid &= exit_idx > entry_idx
    start = arms[rows, sides, exit_idx]
    end = arms[rows, sides, exit_idx + 1]
    fraction = start[..., 2] / np.maximum(1.0e-10, start[..., 2] - end[..., 2])
    shoulder = start + (end - start) * fraction.clip(0.0, 1.0)[..., None]
    i = np.arange(h + 1)
    rim = np.where((i <= exit_idx[..., None])[..., None], shoulder[:, :, None, :], arms)
    boundary = np.concatenate((rim[:, 0], rim[:, 1, -2::-1]), axis=1)
    # A non-central interior point avoids a diagonal through both tails.
    centre = 0.243 * shoulder[:, 0] + 0.257 * shoulder[:, 1] + 0.5 * p[:, h]
    v1 = boundary - centre[:, None]
    v2 = np.roll(v1, -1, axis=1)
    normals = np.cross(v1, v2)
    vec = arms[:, :, 1:] - arms[:, :, :-1]
    rel = arms[:, :, :-1] - centre[:, None, None, :]
    side0 = np.einsum("tsij,tkj->tsik", rel, normals)
    side1 = side0 + np.einsum("tsij,tkj->tsik", vec, normals)
    possible = ((side0 < 0) != (side1 < 0)) & (
        i[:-1][None, None, :, None] <= entry_idx[:, :, None, None]
    )
    frame, side, segment, face = np.nonzero(possible)
    ray = vec[frame, side, segment]
    offset = rel[frame, side, segment]
    edge1 = v1[frame, face]
    edge2 = v2[frame, face]
    q = np.cross(ray, edge2)
    det = dot(edge1, q)
    inv = np.divide(1.0, det, out=np.zeros_like(det), where=np.abs(det) > 1.0e-15)
    u = dot(offset, q) * inv
    r = np.cross(offset, edge1)
    v = dot(ray, r) * inv
    along = dot(edge2, r) * inv
    keep = (
        (np.abs(det) > 1.0e-15)
        & (u >= 0.0)
        & (v > 0.0)
        & (u + v <= 1.0)
        & (along >= 0.0)
        & (along <= 1.0)
    )
    keys = (frame[keep], side[keep])
    counts = np.zeros((steps, 2), int)
    unsigned = np.zeros_like(counts)
    advance = np.zeros((steps, 2))
    np.add.at(counts, keys, -np.sign(det[keep]).astype(int))
    np.add.at(unsigned, keys, 1)
    np.maximum.at(advance, keys, segment[keep] + along[keep])
    # A true cow hitch has opposing winding directions when the chain is
    # read in its single material order. Here both halves run tip to centre.
    angle = np.unwrap(np.arctan2(arms[..., 1], arms[..., 2]), axis=-1)
    wind = (angle[:, :, -1] - angle[:, :, 0]) / (2 * np.pi)
    crest = arms[rows, sides, z.argmax(axis=2)]
    return {
        "valid": valid,
        "counts": counts,
        "unsigned": unsigned,
        "advance": advance,
        "wind": wind,
        "shoulder": shoulder,
        "crest": crest,
        "entry": entry_idx,
        "exit": exit_idx,
    }


def history(points):
    pieces = [_intersections(points[j : j + 128]) for j in range(0, len(points), 128)]
    return {k: np.concatenate([part[k] for part in pieces]) for k in pieces[0]}


def check_threading(points, locked):
    """Verify signed crossing, then travel of material through the loop.

    The closing edge between the two shoulders is on the far side of
    the pole.  A virtual crossing of this edge, a doubled-back tail, or
    pulling the bight over a rod end must not count as threading.
    """
    require(points.shape[1:] == (N + 1, 3) and 1 < locked < len(points), "Missing lock history")
    x = history(points)
    require(x["valid"].all(), "The two rope halves did not stay draped over the bar")
    require(
        (x["crest"][:, :, 2] > BAR_RADIUS).all()
        and (x["crest"][:, 1, 0] - x["crest"][:, 0, 0] > DIAMETER - TOL).all(),
        "Lost strand order over the bar",
    )
    require(
        (points[0, [0, -1], 1] < -RADIUS).all()
        and points[0, HALF, 1] > RADIUS
        and points[0, HALF, 2] < points[0, 0, 2],
        "Start with an open bight and two unthreaded tails",
    )
    crossings = []
    for k in range(2):
        count = x["counts"][:, k]
        change = np.flatnonzero(np.diff(count)) + 1
        require(
            count[0] == 0
            and count[-1] == 1
            and len(change) == 1
            and np.array_equal(count, x["unsigned"][:, k]),
            "Tail did not pass the bight exactly once",
        )
        step = int(change[0])
        progress = x["advance"][:, k]
        require(
            0 < step < locked and progress[step] < 0.25 and (np.abs(np.diff(progress)) < 0.6).all(),
            "Threading skipped the free tip or a rope section",
        )
        require(
            (progress[locked:] * PITCH > max(4 * DIAMETER, 0.056)).all(),
            "Insufficient material through the bight",
        )
        require(
            ((x["wind"][locked:, k] > 0.88) & (x["wind"][locked:, k] < 1.20)).all(),
            "Lost opposing wrap around the bar",
        )
        # The trace starts at PhysX fetch 1, with no pre-roll pose at index 0.
        crossings.append(step + 1)
    # Wind is measured from each end towards the bight. Report signs for
    # the actual contiguous rope in the order cord_00 to cord_59.
    return {
        "crossing_steps": crossings,
        "tip_order": [("cord_00", f"cord_{N - 1:02d}")[i] for i in np.argsort(crossings)],
        "final_signed_turns": (x["wind"][-1] * [1.0, -1.0]).tolist(),
        "min_tail_through_mm": (PITCH * 1000 * x["advance"][locked:].min(axis=0)).tolist(),
    }


def check_lock(points, locked, rate):
    """Apply the same radial and unloaded-drift limits as the physical rig."""
    require(0 < locked < len(points) - rate, "No unloaded observation window")
    radius = norm(points[:, HALF, 1:])
    require(
        radius[locked:].max() <= BAR_RADIUS + 3 * DIAMETER
        and radius[locked:].max() < 0.62 * radius[0],
        "Bight not seated against the bar",
    )
    require(abs(radius[locked] - radius[-1]) < DIAMETER, "Knot loosened after tension")
    drift = norm(points[-1] - points[-rate - 1 :]).max()
    require(drift < RADIUS, "Knot or free ends still moving after release")
    return {
        "bight_at_lock_mm": 1000 * radius[locked],
        "max_locked_radius_mm": 1000 * radius[locked:].max(),
        "final_bight_mm": 1000 * radius[-1],
        "final_second_motion_mm": 1000 * drift,
    }
