"""Measure a supported wipe from 480 Hz PhysX reports in the moving slate frame.

Body poses are world metres and xyzw quaternions. All geometry calculations
below use millimetres. Each cell of the moving slate is a texel. Measure the
120 x 80 mm stroke, removal of actual chalk, and the protected heading separately.
"""

from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .safety import RIGID_MM, require

RATE = 480
SUBSTEPS = 8
MIN_LOAD_N = 0.005
MIN_SLIDE_MM_S = 1.0
MIN_CHALK_FRACTION = 0.99
CELL_MM = 0.5
WIDTH, HEIGHT = 120, 80
CENTER_Z = 154.0
SLATE_MM = 192
SIZE = int(SLATE_MM / CELL_MM)
KEEP_Z = 210.0
KEEP_ROW = int((KEEP_Z - CENTER_Z + SLATE_MM / 2) / CELL_MM)
TARGET = (
    slice(int((SLATE_MM - HEIGHT) / (2 * CELL_MM)), int((SLATE_MM + HEIGHT) / (2 * CELL_MM))),
    slice(int((SLATE_MM - WIDTH) / (2 * CELL_MM)), int((SLATE_MM + WIDTH) / (2 * CELL_MM))),
)
SOURCE = Path(__file__).parents[1] / "models" / "erase_board_source"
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


@lru_cache(maxsize=1)
def slate():
    """Keep row zero at the bottom, as in the board's UV coordinates."""

    def read(name):
        with Image.open(SOURCE / name) as image:
            require(image.size == (SIZE, SIZE), "Wrong slate resolution")
            return np.asarray(image.convert("RGBA"))[::-1]

    clean, written = read("slate_clean.png"), read("slate_chalk.png")
    ink = np.any(clean != written, axis=2)
    require(ink[TARGET].any() and ink[KEEP_ROW:].any(), "Missing chalk or header")
    require(ink.sum() == ink[TARGET].sum() + ink[KEEP_ROW:].sum(), "Chalk outside regions")
    ink.setflags(write=False)
    return clean, written, ink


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
def band_cells(pose, cell_mm, *, whole_slate=False):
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
    width, height = (SLATE_MM, SLATE_MM) if whole_slate else (WIDTH, HEIGHT)
    origin = [-width / 2, CENTER_Z - height / 2]
    xy = (xyz[:, [0, 2]] - origin) / cell_mm - 0.5
    index = inv.reshape(-1, 3)
    a, b, c = (xy[col] for col in index.T)
    rows, cols = int(height / cell_mm), int(width / cell_mm)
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
    return e, rb, re, offset + rel[:, :, 2] * FELT_APEX, angles, float(drift.max()), deepest


def face_points(contacts, b, e, rb, re):
    """Reject rail, back, side, grazing, and unloaded proximity reports."""
    points = []
    direct = False
    force = 0.0
    for c in contacts:
        if c.force <= 1e-6:
            continue
        world = np.asarray(c.point) * 1000
        p = rb.T @ (world - b)
        # The contact position may lie on either member of the pair.
        # Allow the two 0.25 mm contact envelopes plus the rigid budget
        # for identifying the surface only. A compressive load is mandatory.
        if abs(p[0]) > 87 or not 64 <= p[2] <= 244 or abs((p - CENTER) @ INWARD) > 1.0:
            continue
        # A loaded hit on the heading fails even for a reversed tool.
        if p[2] >= KEEP_Z:
            direct = True
        # Contact normals point towards the first actor (here the eraser).
        if -(rb.T @ c.normal) @ INWARD < COS_LIMIT:
            continue
        q = re.T @ (world - e)
        if (
            abs(q[0]) <= 52
            and abs(q[1]) <= 28
            and 35 <= q[2] <= FELT_APEX + 1
            and -np.dot(re[:, 2], c.normal) >= COS_LIMIT
        ):
            points.append((p[0], p[2]))
            force += c.force
    return points, force, direct


class Report(NamedTuple):
    pads: np.ndarray
    desk: float
    touching: bool
    pair: bool
    force: float


class Chalk:
    """Accumulate measured substeps identically in the Viewer and offline oracle."""

    def __init__(self):
        self.wiped = np.zeros((SIZE, SIZE), dtype=bool)
        self.narrow = np.zeros_like(self.wiped)
        self.raw_mask = footprint()
        self.contact_bounds = []
        self.previous_tip = None
        self.peak_depth = 0.0
        self.keepout_steps = 0
        self.sliding_steps = 0

    def rgba(self):
        """A top-down copy for Kit. A failed stroke also shows its damage."""
        clean, written, _ = slate()
        pixels = written.copy()
        pixels[self.wiped] = clean[self.wiped]
        return pixels[::-1].copy()

    def metrics(self):
        _, _, ink = slate()
        erased = ink & self.wiped
        return {
            "chalk_pixels": int(ink[TARGET].sum()),
            "chalk_erased_pixels": int(erased[TARGET].sum()),
            "chalk_erased_fraction": float(erased[TARGET].sum() / ink[TARGET].sum()),
            "keepout_pixels": int(ink[KEEP_ROW:].sum()),
            "keepout_erased_pixels": int(erased[KEEP_ROW:].sum()),
            "keepout_erased_fraction": float(erased[KEEP_ROW:].sum() / ink[KEEP_ROW:].sum()),
            "keepout_contact_steps": self.keepout_steps,
            "keepout_z_mm": KEEP_Z,
            "sliding_steps": self.sliding_steps,
            "min_slide_mm_s": MIN_SLIDE_MM_S,
        }

    def update(self, sample):
        """Consume one report, even when no viewport frame is requested."""
        b, e = np.asarray((sample.board[:3], sample.eraser[:3])) * 1000
        rb, re = Rotation.from_quat([sample.board[3:], sample.eraser[3:]]).as_matrix()
        rotation = rb.T @ re
        offset = rb.T @ (e - b)
        tip = offset + rotation[:, 2] * FELT_APEX
        previous, self.previous_tip = self.previous_tip, None
        pads = np.zeros((2, 5))
        desk, touching = 0.0, False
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
                self.peak_depth = max(self.peak_depth, c.depth)
                require(c.depth <= RIGID_MM, "Eraser penetration")
                if c.force > 1e-6 or c.depth > 0:
                    pair.append(c)
            elif c.b == "desk":
                if c.a == "eraser":
                    desk += c.force / SUBSTEPS
            elif c.b in ("eraser", "chalkboard"):
                right = c.a.startswith("right_")
                tool = c.b == "eraser"
                require(not (tool and c.a.startswith("left_")), "Left hand touched eraser")
                require(
                    (right if tool else c.a.startswith("left_")) and c.a.endswith("_DIP_Link"),
                    "Wrong grasp link",
                )
                side = int(tool)
                touching = True
                if c.kind == "soft":
                    digit = c.a.split("_")[1]
                    require(digit in DIGITS[:5], "Unknown fingertip")
                    origin, axes = (e, re) if tool else (b, rb)
                    point = axes.T @ (np.asarray(c.point) * 1000 - origin)
                    direction = -1 if digit == "thumb" else 1
                    if tool:
                        on_grip = 20 <= direction * point[1] <= 30 and 0 < point[2] < 24
                    else:
                        on_grip = 245 <= point[2] <= 274 and direction * point[1] > 0
                    if on_grip and direction * np.dot(axes[:, 1], c.normal) > 0.5:
                        pads[side, DIGITS.index(digit)] += c.force
        report = Report(pads, desk, touching, bool(pair), 0.0)
        if not pair:
            return report

        pts, load, direct = face_points(pair, b, e, rb, re)
        if load < MIN_LOAD_N:
            self.keepout_steps += int(direct)
            return report
        imprint(self.raw_mask, pts)
        self.contact_bounds.extend(pts)

        # Check the entire protected strip, including blank spaces and even
        # static touches. Never clip the projection at the exercise boundary.
        pose = tuple(np.column_stack((rotation, offset)).ravel())
        cells, gaps = band_cells(pose, CELL_MM, whole_slate=True)
        if direct or np.any(cells >= KEEP_ROW * SIZE):
            self.keepout_steps += 1

        # A neighbouring substep cannot supply the load, grip or alignment.
        steady = (pads[:, 0] > MIN_LOAD_N) & (pads[:, 1:].max(axis=1) > MIN_LOAD_N)
        if not (
            steady.all()
            and sample.index_above_little_mm > 0
            and rotation[:, 2] @ INWARD >= COS_LIMIT
        ):
            return report

        # Relative velocity of the felt apex along the moving slate. Never
        # interpolate a stroke between two poses or count a stationary press.
        self.previous_tip = tip
        if previous is not None:
            delta = tip - previous
            tangential = delta - INWARD * (delta @ INWARD)
            if np.linalg.norm(tangential) * RATE >= MIN_SLIDE_MM_S:
                self.wiped.flat[cells] = True
                self.narrow.flat[cells[gaps <= NARROW_MM]] = True
                self.sliding_steps += 1
        return report._replace(force=load)


def measure(frames, *, mask=None):
    """Measure the complete run, including failed strokes, without awarding success."""
    labels = [frame.label for frame in frames]
    wiping = np.flatnonzero(np.array(labels) == "Wipe")
    require(len(wiping) and np.all(np.diff(wiping) == 1), "Missing continuous wipe")
    require(all(len(frame.samples) == SUBSTEPS for frame in frames), "Missing substep")
    samples = [s for frame in frames for s in frame.samples]
    e, rb, re, rel, angle, drift, depth = geometry(samples)
    chalk = Chalk()
    forces = np.zeros(len(samples))
    pad_loads = np.zeros((len(samples), 2, 5))
    web = np.array([s.index_above_little_mm for s in samples])
    require(np.isfinite(web).all(), "Invalid knuckle data")
    on_table = np.zeros(len(frames))
    touching = np.zeros(len(frames), dtype=bool)
    if mask is None:
        mask = footprint()
    require(mask.shape == footprint().shape and not mask.any(), "Invalid initial mask")
    start, stop = wiping[0] * SUBSTEPS, (wiping[-1] + 1) * SUBSTEPS
    for i, sample in enumerate(samples):
        tick = i // SUBSTEPS
        report = chalk.update(sample)
        pad_loads[i] = report.pads
        on_table[tick] += report.desk
        touching[tick] |= report.touching
        forces[i] = report.force
        if report.pair:
            start, stop = min(start, i), max(stop, i + 1)

    mask[:] = chalk.wiped[TARGET]
    narrow = chalk.narrow[TARGET]
    raw_mask, contact_bounds = chalk.raw_mask, chalk.contact_bounds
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
        **chalk.metrics(),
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
        "eraser_board_rigid_max_mm": chalk.peak_depth,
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
    require(result["chalk_erased_fraction"] >= MIN_CHALK_FRACTION, "Chalk left on the slate")
    require(
        result["keepout_contact_steps"] == 0 and result["keepout_erased_pixels"] == 0,
        "Protected header touched",
    )
    return result
