"""Measure a supported wipe from 480 Hz PhysX reports in the moving slate frame.

Body poses are world metres and xyzw quaternions. All geometry calculations
below use millimetres. The virtual 120 x 80 mm region is centred between the
inner edges of the rails (about 63 and 245 mm above the feet). No chalk or
dirt removal is inferred from coverage.
"""

from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .safety import RIGID_MM, require

RATE = 480
SUBSTEPS = 8
MIN_LOAD_N = 0.005
CELL_MM = 0.5
WIDTH, HEIGHT = 120, 80
CENTER_Z = 154.0
FELT_APEX = 40.85767
Z_MIN = CENTER_Z - HEIGHT / 2
BOARD_START = np.array([0, 750, 822.9])
ERASER_START = np.array([40, 440, 822.9])
# Least-squares fit to the front slate vertices inside the wood surround.
# The maximum residual is under 0.016 mm. The surface faces local -Y.
FRONT = -4.80457465
INWARD = np.array([0.0000035791, 1.0, 0.0001315151])
INWARD /= np.linalg.norm(INWARD)
CENTER = np.array([0.0, FRONT, CENTER_Z])
COS_LIMIT = np.cos(np.deg2rad(15))
DIGITS = ("thumb", "index", "middle", "ring", "little", "palm")


class Contact(NamedTuple):
    a: str
    b: str
    kind: str
    force: float
    depth: float
    point: tuple
    normal: tuple


class Sample(NamedTuple):
    board: tuple
    eraser: tuple
    elbow: float
    contacts: list[Contact]
    index_above_little_mm: float


def footprint():
    return np.zeros((int(HEIGHT / CELL_MM), int(WIDTH / CELL_MM)), dtype=bool)


BAND_MM = 2.0
NARROW_MM = 1.5


@lru_cache(maxsize=1)
def felt_mesh():
    """Original eraser triangles, restricted to the raised black face.

    The plastic-to-fabric seam lies below 24 mm. At the permitted angles
    even a point 55 mm off centre with local height 24 cannot reach the
    band. Triangles intersecting this cut are retained and tested per cell.
    """
    from pxr import Usd

    path = Path(__file__).parents[1] / "models" / "proposal_05_erase_board_physics.usdc"
    stage = Usd.Stage.Open(str(path))
    mesh = stage.GetPrimAtPath("/eraser/mesh")
    vertices = np.asarray(mesh.GetAttribute("points").Get(), float) * 1000
    require(np.all(np.asarray(mesh.GetAttribute("faceVertexCounts").Get()) == 3), "Nontriangle")
    faces = np.asarray(mesh.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3)
    faces = faces[vertices[faces, 2].max(axis=1) >= 24]
    ids, remapped = np.unique(faces, return_inverse=True)
    return vertices[ids], remapped.reshape(-1, 3)


@lru_cache(maxsize=128)
def band_cells(pose, cell_mm):
    """Intersect board-normal rays through cell centres with the actual mesh.

    Keep the interpolated signed gap for each intersection. No bridging
    between contacts, poses or triangles. All coordinates here are in mm.
    """
    vertices, faces = felt_mesh()
    transform = np.reshape(pose, (3, 4))
    rotation, offset = transform[:, :3], transform[:, 3]
    gap = -vertices @ (rotation.T @ INWARD) - (offset - CENTER) @ INWARD
    inside = gap <= BAND_MM
    use = inside[faces[:, 0]] | inside[faces[:, 1]] | inside[faces[:, 2]]
    tri = faces[use]
    ids, inv = np.unique(tri, return_inverse=True)
    xyz = vertices[ids] @ rotation.T + offset + gap[ids, None] * INWARD
    xy = (xyz[:, [0, 2]] - [-WIDTH / 2, Z_MIN]) / cell_mm - 0.5
    index = inv.reshape(-1, 3)
    a, b, c = (xy[col] for col in index.T)
    rows, cols = int(HEIGHT / cell_mm), int(WIDTH / cell_mm)
    low = np.ceil(np.minimum(np.minimum(a, b), c)).astype(int).clip(min=0)
    high = np.floor(np.maximum(np.maximum(a, b), c)).astype(int)
    span = (np.minimum(high, [cols - 1, rows - 1]) - low + 1).clip(min=0)
    counts = span[:, 0] * span[:, 1]
    which = np.repeat(np.arange(len(counts)), counts)
    where = np.arange(len(which)) - np.repeat(np.cumsum(counts) - counts, counts)
    y, x = np.divmod(where, span[which, 0])
    x += low[which, 0]
    y += low[which, 1]
    # Barycentric interpolation clips triangles that straddle the band.
    u, v = b - a, c - a
    den = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    dx, dy = x - a[which, 0], y - a[which, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        j = (dx * v[which, 1] - dy * v[which, 0]) / den[which]
        k = (dy * u[which, 0] - dx * u[which, 1]) / den[which]
    hit = (j >= 0) & (k >= 0) & (j + k <= 1)
    weights = np.column_stack((1 - j[hit] - k[hit], j[hit], k[hit]))
    faces_hit = tri[which[hit]]
    dist = (weights * gap[faces_hit]).sum(axis=1)
    height = (weights * vertices[faces_hit, 2]).sum(axis=1)
    valid = (height >= 24) & (dist >= -RIGID_MM) & (dist <= BAND_MM)
    return (y[hit] * cols + x[hit])[valid], dist[valid]


def project_felt(mask, narrow, rotation, offset):
    pose = tuple(np.column_stack((rotation, offset)).ravel())
    cells, gaps = band_cells(pose, CELL_MM)
    mask.flat[cells] = True
    narrow.flat[cells[gaps <= NARROW_MM]] = True


def imprint(mask, points):
    """Rasterize one simultaneous load-bearing contact manifold.

    Intersect the contact hull with horizontal scan lines through cell centres.
    A two-point manifold marks only its line, a single point only its own cell.
    Never join different times, extrapolate across gaps or stamp the tool box.
    """
    xy = (np.asarray(points) - [-WIDTH / 2, Z_MIN]) / CELL_MM
    rows, cols = mask.shape
    for x, y in xy:
        if 0 <= x < cols and 0 <= y < rows:
            mask[int(y), int(x)] = True
    if len(xy) < 2:
        return
    # The two extreme intersections of all chords are the boundary of the
    # convex hull, even for duplicate or collinear PhysX manifold points.
    z = np.arange(rows) + 0.5
    lo, hi = np.full(rows, np.inf), np.full(rows, -np.inf)
    for i, (x0, z0) in enumerate(xy):
        for x1, z1 in xy[:i]:
            if z0 == z1:
                if 0 <= z0 < rows:
                    lo[int(z0)] = min(lo[int(z0)], x0, x1)
                    hi[int(z0)] = max(hi[int(z0)], x0, x1)
                continue
            t = (z - z0) / (z1 - z0)
            inside = (t >= 0) & (t <= 1)
            x = x0 + t * (x1 - x0)
            np.minimum(lo, x, out=lo, where=inside)
            np.maximum(hi, x, out=hi, where=inside)
    active = np.flatnonzero((hi >= 0) & (lo < cols))
    for j in active:
        mask[j, max(0, int(lo[j])) : min(cols, int(hi[j]) + 1)] = True


@lru_cache(maxsize=1)
def eraser_vertices():
    """Extreme points give the exact maximum of a plane distance over the mesh."""
    from pxr import Usd

    path = Path(__file__).parents[1] / "models" / "proposal_05_erase_board_physics.usdc"
    stage = Usd.Stage.Open(str(path))
    v = np.asarray(stage.GetPrimAtPath("/eraser/mesh").GetAttribute("points").Get(), float) * 1000
    return v[ConvexHull(v).vertices]


def geometry(samples):
    poses = np.array([(s.board, s.eraser) for s in samples], dtype=float)
    require(poses.shape == (len(samples), 2, 7) and np.isfinite(poses).all(), "Invalid pose")
    quat = poses[:, :, 3:]
    require(np.allclose(np.linalg.norm(quat, axis=2), 1, atol=1e-5), "Invalid rotation")
    b, e = (poses[:, i, :3] * 1000 for i in range(2))
    rb, re = (Rotation.from_quat(quat[:, i]).as_matrix() for i in range(2))
    require(
        np.allclose(b[0], BOARD_START, atol=0.2, rtol=0)
        and np.allclose(e[0], ERASER_START, atol=0.2, rtol=0)
        and np.allclose((rb[0], re[0]), np.eye(3), atol=1e-4),
        "Unexpected start",
    )
    # A rotating easel can have stationary feet. Track the four corners of
    # the entire writing surface as well as the body origin.
    drift = np.linalg.norm(b - BOARD_START, axis=1)
    for x in (-88, 88):
        for z in (63, 245):
            corner = np.array([x, FRONT, z])
            delta = (b - BOARD_START) + rb @ corner - corner
            drift = np.maximum(drift, np.linalg.norm(delta, axis=1))
    require(drift.max() <= 20, "Slate displacement exceeds 20 mm")
    local = rb.transpose(0, 2, 1)
    offset = (local @ (e - b)[:, :, None])[:, :, 0]
    rel = local @ re
    # The raised black fabric is on local +Z. The flat -Z face is the shell.
    angles = np.rad2deg(np.arccos(np.clip(rel[:, :, 2] @ INWARD, -1, 1)))
    plane = (offset - CENTER) @ INWARD
    verts = eraser_vertices()
    near = np.flatnonzero(plane > -np.linalg.norm(verts, axis=1).max())
    deepest = 0.0
    for part in range(0, len(near), 128):
        ids = near[part : part + 128]
        support = ((INWARD @ rel[ids]) @ verts.T).max(axis=1)
        deepest = max(deepest, float(np.max(plane[ids] + support)))
    require(deepest <= RIGID_MM, "Eraser crossed the slate plane")
    return b, e, rb, re, offset + rel[:, :, 2] * FELT_APEX, angles, float(drift.max()), deepest


def face_points(contacts, b, e, rb, re):
    """Reject rail, back, side, grazing, and unloaded proximity reports."""
    points = []
    force = 0.0
    for c in contacts:
        if c.force <= 1e-6:
            continue
        normal = rb.T @ c.normal
        # Contact normals point towards the first actor (here the eraser).
        if -(normal @ INWARD) < COS_LIMIT:
            continue
        world = np.asarray(c.point) * 1000
        p = rb.T @ (world - b)
        q = re.T @ (world - e)
        # The contact position may lie on either member of the pair.
        # Allow the two 0.25 mm contact envelopes plus the rigid budget
        # for identifying the surface only. A compressive load is mandatory.
        if (
            abs(p[0]) <= 87
            and 64 <= p[2] <= 244
            and abs((p - CENTER) @ INWARD) <= 1.0
            and abs(q[0]) <= 52
            and abs(q[1]) <= 28
            and 35 <= q[2] <= FELT_APEX + 1
            and -np.dot(re[:, 2], c.normal) >= COS_LIMIT
        ):
            points.append((p[0], p[2]))
            force += c.force
    return points, force


def measure(frames, *, mask=None):
    """Measure the complete run, including failed strokes, without awarding success."""
    labels = [frame.label for frame in frames]
    wiping = np.flatnonzero(np.array(labels) == "Wipe")
    require(len(wiping) and np.all(np.diff(wiping) == 1), "Missing continuous wipe")
    require(all(len(frame.samples) == SUBSTEPS for frame in frames), "Missing substep")
    samples = [s for frame in frames for s in frame.samples]
    b, e, rb, re, rel, angle, drift, depth = geometry(samples)
    forces = np.zeros(len(samples))
    # Only the right hand may touch the eraser, including during the pivot.
    pad_loads = np.zeros((len(samples), 2, 5))
    raw_mask = footprint()
    narrow = footprint()
    contact_bounds = []
    web = np.array([s.index_above_little_mm for s in samples])
    require(np.isfinite(web).all(), "Invalid knuckle data")
    on_table = np.zeros(len(frames))
    touching = np.zeros(len(frames), dtype=bool)
    if mask is None:
        mask = footprint()
    require(mask.shape == footprint().shape and not mask.any(), "Invalid initial mask")
    start, stop = wiping[0] * SUBSTEPS, (wiping[-1] + 1) * SUBSTEPS
    peak_depth = 0.0
    for i, sample in enumerate(samples):
        tick = i // SUBSTEPS
        pair = []
        for c in sample.contacts:
            require(
                np.isfinite(c.force)
                and c.force >= 0
                and np.isfinite(c.depth)
                and np.isfinite(c.point).all()
                and np.isfinite(c.normal).all()
                and abs(np.dot(c.normal, c.normal) - 1) < 0.001,
                "Invalid contact",
            )
            if (c.a, c.b) == ("eraser", "chalkboard"):
                require(c.kind == "rigid", "Invalid working pair")
                peak_depth = max(peak_depth, c.depth)
                require(c.depth <= RIGID_MM, "Eraser penetration")
                if c.force > 1e-6 or c.depth > 0:
                    start, stop = min(start, i), max(stop, i + 1)
                    pair.append(c)
            elif c.b == "desk":
                if c.a == "eraser":
                    on_table[tick] += c.force / SUBSTEPS
            elif c.b in ("eraser", "chalkboard"):
                right = c.a.startswith("right_")
                tool = c.b == "eraser"
                require(not (tool and c.a.startswith("left_")), "Left hand touched eraser")
                require(
                    (right if tool else c.a.startswith("left_")) and c.a.endswith("_DIP_Link"),
                    "Wrong grasp link",
                )
                side = int(tool)
                touching[tick] = True
                if c.kind == "soft":
                    digit = c.a.split("_")[1]
                    require(digit in DIGITS[:5], "Unknown fingertip")
                    origin, axes = (e[i], re[i]) if tool else (b[i], rb[i])
                    point = axes.T @ (np.asarray(c.point) * 1000 - origin)
                    direction = -1 if digit == "thumb" else 1
                    if tool:
                        on_grip = 20 <= direction * point[1] <= 30 and 0 < point[2] < 24
                    else:
                        on_grip = 245 <= point[2] <= 274 and direction * point[1] > 0
                    if on_grip and direction * np.dot(axes[:, 1], c.normal) > 0.5:
                        pad_loads[i, side, DIGITS.index(digit)] += c.force
        if pair:
            pts, loads = face_points(pair, b[i], e[i], rb[i], re[i])
            if loads < MIN_LOAD_N:
                continue
            imprint(raw_mask, pts)
            contact_bounds.extend(pts)
            # Grip and brace are tested in this same 480 Hz report. A good
            # neighbouring substep cannot authorize an unloaded pose.
            pads = pad_loads[i]
            steady = (pads[:, 0] > MIN_LOAD_N) & (pads[:, 1:].max(axis=1) > MIN_LOAD_N)
            if not steady.all() or web[i] <= 0 or angle[i] > 15:
                continue
            forces[i] = loads
            project_felt(mask, narrow, rb[i].T @ re[i], rb[i].T @ (e[i] - b[i]))

    # Include seating and lift-off contact, even when outside the commanded
    # stroke. An intermittent stroke cannot shorten its own denominator.
    window = slice(start, stop)
    peak_angle = float(angle[window].max())
    contact_steps = int(np.count_nonzero(forces[window] >= MIN_LOAD_N))
    ratio = contact_steps / (stop - start)
    coverage = float(mask.mean())
    path = rel[window, 0]
    turn = int(path.argmin())
    held = pad_loads.reshape(len(frames), SUBSTEPS, 2, 5).mean(axis=1)
    grip = (held[:, :, 0] > MIN_LOAD_N) & (held[:, :, 1:].max(axis=2) > MIN_LOAD_N)
    first, last = start // SUBSTEPS, (stop - 1) // SUBSTEPS
    lifted = np.flatnonzero(e[:, 2] > ERASER_START[2] + 10)
    clear = RATE // SUBSTEPS // 2
    # Height of the lowest vertex, even while rolling onto an edge.
    bottom = np.empty(len(e))
    verts = eraser_vertices()
    for i in range(0, len(e), 128):
        sl = slice(i, i + 128)
        bottom[sl] = e[sl, 2] + (re[sl, 2] @ verts.T).min(axis=1)
    airborne = np.flatnonzero(bottom > 832.5)
    carried = bool(len(lifted) and len(airborne) and airborne[0] < start and airborne[-1] >= stop)
    carry = slice(airborne[0] // SUBSTEPS, airborne[-1] // SUBSTEPS + 1) if carried else slice(0, 0)
    # A flip about the face normal preserves the felt normal but reverses
    # both the long edge and the ordering of the contact sides.
    vertical = (rb[window, :, 2] * re[window, :, 0]).sum(axis=1)
    upright = np.rad2deg(np.arccos(np.clip(vertical, -1, 1)))
    settled = bool(
        len(frames) >= last + 1 + clear
        and not touching[-clear:].any()
        and np.all(on_table[-clear:] > MIN_LOAD_N)
        and np.max(np.abs(bottom[-clear * SUBSTEPS :] - 822.5)) <= 1
    )
    touched = np.flatnonzero(touching)
    return {
        "target_mm": [WIDTH, HEIGHT],
        "center_mm": CENTER.tolist(),
        "cell_mm": CELL_MM,
        "covered_cells": int(mask.sum()),
        "cells": mask.size,
        "coverage": coverage,
        "band_mm": BAND_MM,
        "narrow_band_mm": NARROW_MM,
        "narrow_covered_cells": int(narrow.sum()),
        "narrow_coverage": float(narrow.mean()),
        "raw_covered_cells": int(raw_mask.sum()),
        "raw_contact_coverage": float(raw_mask.mean()),
        "raw_contact_count": len(contact_bounds),
        "raw_xz_min_mm": np.min(contact_bounds, axis=0).tolist() if contact_bounds else [],
        "raw_xz_max_mm": np.max(contact_bounds, axis=0).tolist() if contact_bounds else [],
        "max_angle_deg": peak_angle,
        "wipe_start_step": int(start + 1),
        "wipe_end_step": int(stop),
        "wipe_steps": int(stop - start),
        "effective_steps": contact_steps,
        "effective_seconds": contact_steps / RATE,
        "contact_fraction": ratio,
        "stroke_mm": [float(path[0] - path[turn]), float(path[-1] - path[turn])],
        "board_max_displacement_mm": drift,
        "mesh_plane_max_mm": depth,
        "eraser_board_rigid_max_mm": peak_depth,
        "wipe_force_mean_N": float(forces[window].mean()),
        "wipe_force_max_N": float(forces[window].max()),
        "pad_peak_N": held.max(axis=0).tolist(),
        "min_index_above_little_mm": float(web[window].min()),
        "max_long_axis_tilt_deg": float(upright.max()),
        "descent_mm": float(rel[start, 2] - rel[stop - 1, 2]),
        "left_brace_lost_ticks": int(np.count_nonzero(~grip[first : last + 1, 0])),
        "right_grip_lost_ticks": int(np.count_nonzero(~grip[first : last + 1, 1])),
        "carried": carried,
        "carry_lost_ticks": int(np.count_nonzero(~grip[carry, 1])),
        "wipe_table_contact": bool(on_table[first : last + 1].any()),
        "settled": settled,
        "returned_xyz_mm": e[-1].tolist(),
        "hands_clear_seconds": float((len(frames) - touched[-1] - 1) / 60) if touched.size else 0.0,
    }


def check(frames, *, mask=None):
    result = measure(frames, mask=mask)
    require(result["max_angle_deg"] <= 15, "Face angle exceeds 15 degrees")
    require(result["min_index_above_little_mm"] > 0, "Right hand upside down")
    require(result["max_long_axis_tilt_deg"] <= 15, "Long edge not upright")
    require(result["descent_mm"] > 0, "No downward progress")
    require(min(result["stroke_mm"]) >= WIDTH / 2, "Missing return stroke")
    require(result["carried"], "Missing carry")
    require(not result["left_brace_lost_ticks"], "Lost left-hand frame brace")
    require(not result["right_grip_lost_ticks"], "Lost right-hand eraser grip")
    require(not result["carry_lost_ticks"], "Lost eraser during carry")
    require(not result["wipe_table_contact"], "Eraser on table during wipe")
    require(result["settled"], "Missing hands-free table return")
    require(result["contact_fraction"] >= 0.9, "Effective contact below 90%")
    require(result["coverage"] >= 0.9, "Contact footprint below 90%")
    return result
