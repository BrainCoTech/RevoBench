"""Replay every 480 Hz contact and both measured hand frames, in tabletop mm."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection
from scipy.spatial.transform import Rotation

from .safety import RIGID_MM, require, verify_hand_posture, verify_motion

TASK = "proposal_16_extract_brushpen"
RATE = 480
BODIES = ("book", "brushpen")
SIDES = ("left", "right")
DIGITS = ("thumb", "index", "middle", "ring", "little")
ORIGIN = np.array([0, 0.60, 0.8225])
MODELS = Path(__file__).parents[1] / "models"
SETTLE = RATE // 2
MIN_LOAD = 0.005
TIP = ("hairs", "point")
# Tick numbers are one-based. The right hand must already be closed before
# extraction starts, and stay closed until the brush is back on the desk.
WORK = {"left": (220, 440), "right": (278, 418)}
PHASES = (
    (32, "Gravity"),
    (146, "Reach"),
    (205, "Steady book"),
    (235, "Align fingers"),
    (282, "Grasp barrel"),
    (364, "Extract along axis"),
    (388, "Lift clear"),
    (413, "Set down"),
    (448, "Release brush"),
    (488, "Withdraw hands"),
    (604, "Return"),
    (630, "Settle"),
)


@lru_cache
def expected_links():
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    return frozenset(
        p.GetName()
        for p in stage.GetPrimAtPath("/revotron_bimanual").GetChildren()
        if p.GetAttribute("physxContactReport:threshold").Get() == 0
    )


@lru_cache
def geometry():
    """Use the same vertices as the visible brush, down to the last hair."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / (TASK + ".usdc")))
    root = stage.GetPrimAtPath("/World/Objects")

    def points(mesh):
        return np.array(mesh.GetAttribute("points").Get(), float) * 1000

    cover = points(root.GetChild("book").GetChild("hardcover"))
    hull = ConvexHull(cover)
    parts, faces = {}, []
    offset = 0
    for mesh in root.GetChild("brushpen").GetChildren():
        p = points(mesh)
        parts[mesh.GetName()] = p
        indices = np.asarray(mesh.GetAttribute("faceVertexIndices").Get()).reshape(
            -1, 3
        )
        faces.append(indices + offset)
        offset += len(p)
    return cover[hull.vertices], hull.equations, parts, np.vstack(faces)


def check_surfaces(relative, offset):
    """Intersect the complete brush mesh with the cover interior at each step.

    A test of the two ends alone misses a crossing through the middle of a
    long shaft. The inset is solely the common rigid tolerance for replay.
    """
    import fcl

    def surface(vertices, faces):
        model = fcl.BVHModel()
        model.beginModel(len(faces), len(vertices))
        model.addSubModel(vertices, faces)
        model.endModel()
        return fcl.CollisionObject(model)

    _, equations, parts, faces = geometry()
    planes = equations.copy()
    planes[:, 3] += RIGID_MM
    interior = HalfspaceIntersection(planes, np.zeros(3)).intersections
    book = surface(interior, ConvexHull(interior).simplices)
    brush = surface(np.vstack(list(parts.values())), faces)
    request = fcl.CollisionRequest()
    for step, (rot, translation) in enumerate(zip(relative, offset, strict=True), 1):
        brush.setTransform(fcl.Transform(rot, translation))
        require(
            not fcl.collide(book, brush, request, fcl.CollisionResult()),
            f"Brush intersects book at substep {step}",
        )


def measure(poses):
    p = np.asarray(poses, float)
    require(
        p.ndim == 3
        and p.shape[1:] == (2, 7)
        and np.isfinite(p).all()
        and np.allclose(np.linalg.norm(p[:, :, 3:], axis=2), 1, atol=1e-5),
        "Invalid object poses",
    )
    rot = (
        Rotation.from_quat(p[:, :, 3:].reshape(-1, 4)).as_matrix().reshape(-1, 2, 3, 3)
    )
    pos = p[:, :, :3]
    require(
        np.linalg.norm(np.diff(pos, axis=0), axis=2).max() < 3, "Discontinuous path"
    )
    require(
        (np.linalg.norm(np.diff(rot, axis=0), axis=(2, 3)) < 0.25).all(),
        "Discontinuous rotation",
    )
    return pos, rot


def contact_history(rows, links, pos, rot):
    # Vertical support on book and brush, and load transmitted to the
    # underside of the book. Preserve all pairs for the common robot audit.
    loads = np.zeros((len(rows), 2, 5))
    vertical = np.zeros((len(rows), 3))
    touches = np.zeros((len(rows), 2), bool)
    depths = {}
    known = set(links) | {*BODIES, "desk"}
    parts = geometry()[2]
    for i, row in enumerate(rows):
        for a, b, kind, force, depth, x, y, z, nx, ny, nz, ca, cb in row["contacts"]:
            require(a in known and b in known and a != b, "Unknown contact pair")
            point, normal = np.array([x, y, z]), np.array([nx, ny, nz])
            require(
                np.isfinite([force, depth, x, y, z]).all()
                and force >= 0
                and abs(normal @ normal - 1) < 1e-4,
                "Invalid contact report",
            )
            soft = any(link in links and "_DIP_Link" in link for link in (a, b))
            require(
                kind == "rigid" or (kind == "soft" and soft), "Invalid contact class"
            )
            key = (a, b, kind)
            depths[key] = max(depths.get(key, 0), depth)
            if "brushpen" in (a, b):
                shape = ca if a == "brushpen" else cb
                require(shape in parts, "Unknown brush section")
                along = (point - pos[i, 1]) @ rot[i, 1, :, 0]
                require(shape not in TIP and along < 81, "Brush tip touched or pinched")
            if a == "desk" or b in links or b == "book" and a == "brushpen":
                a, b, normal = b, a, -normal
            if a in links:
                # verify_motion handles robot/desk and self contacts.
                if b in BODIES:
                    j = BODIES.index(b)
                    side, _, rest = a.partition("_")
                    digit = rest.partition("_")[0]
                    require(
                        side == SIDES[j] and digit in DIGITS, "Wrong hand on object"
                    )
                    if j:
                        require(-53 <= along <= 76, "Hand outside exposed handle")
                    touches[i, j] = True
                    if kind == "soft":
                        loads[i, j, DIGITS.index(digit)] += force
            elif b == "desk":
                vertical[i, BODIES.index(a)] += force * normal[2]
            else:
                require((a, b) == BODIES, "Unexpected support")
                vertical[i, 2] += force * normal[2]
    return loads, vertical, touches, depths


def book_limits(book, rotation):
    """Measure the centre and every extreme point, accounting for book yaw."""
    delta = book - book[0]
    drift = np.linalg.norm(delta[:, :2], axis=1).max()
    lift = delta[:, 2].max()
    require(drift <= 20, f"Book slipped {drift:.3f} mm")
    require(lift <= 30, f"Book lifted {lift:.3f} mm")
    cover = geometry()[0]
    change = delta[:, :, None] + (rotation - rotation[0]) @ cover.T
    edge = np.hypot(change[:, 0], change[:, 1]).max()
    up = change[:, 2].max()
    require(edge <= 20, f"Book corner moved {edge:.3f} mm")
    require(up <= 30, f"Book edge lifted {up:.3f} mm")
    return {
        "book_drift_mm": float(drift),
        "book_lift_mm": float(lift),
        "max_cover_point_xy_mm": float(edge),
        "max_cover_point_up_mm": float(up),
    }


def check_start(relative, offset, support, touches):
    # Intersect the shaft centreline with the actual cover footprint.
    # The two end points must be outside on opposite sides of the corner.
    cover, _, _, _ = geometry()
    planes = ConvexHull(cover[:, :2]).equations
    start = slice(SETTLE // 2, SETTLE)
    axis = relative[start, :, 0]
    base = offset[start]
    x = np.arange(-119, 120, dtype=float)
    local = base[:, None, :] + axis[:, None, :] * x[None, :, None]
    inside = (local[:, :, :2] @ planes[:, :2].T + planes[:, 2]).max(2) < 0
    require(not inside[:, 0].any(), "Buried butt")
    require(not inside[:, x >= -53].any(), "Handle or tip under cover")
    require(np.all(local[:, :, 2][inside] < cover[:, 2].min()), "Shaft above book")
    length = inside.sum(1).min()
    require(length >= 15, "Missing initial shaft overlap")
    require(not touches[:SETTLE].any(), "Hands disturbed initialization")
    require((support[start, :2].mean(0) > 0.1).all(), "Missing initial desk support")
    require(
        (support[start, 2] > MIN_LOAD).mean() >= 0.95, "No steady book load on shaft"
    )
    return {
        "initial_covered_mm": int(length),
        "initial_exposed_tail_mm": int(inside.argmax(1).min()),
        "initial_book_load_N": float(support[start, 2].mean()),
    }


def check_path(pos, rot, vertical, touches, loads):
    cover, _, parts, _ = geometry()
    brush = np.vstack(list(parts.values()))
    book, pen = rot.transpose(1, 0, 2, 3)
    inv = book.transpose(0, 2, 1)
    relative = inv @ pen
    offset = np.einsum("nij,nj->ni", inv, pos[:, 1] - pos[:, 0])
    metrics = book_limits(pos[:, 0], book)
    metrics.update(check_start(relative, offset, vertical, touches))
    # Project both solids on the book's long axis in the horizontal plane.
    # A positive gap separates the complete footprints even as the cover tips.
    horizontal = book[:, :2, 0].copy()
    horizontal /= np.linalg.norm(horizontal, axis=1, keepdims=True)
    centres = np.einsum("ij,ij->i", pos[:, 1, :2] - pos[:, 0, :2], horizontal)
    pen_axis = np.einsum("ni,nij->nj", horizontal, pen[:, :2])
    book_axis = np.einsum("ni,nij->nj", horizontal, book[:, :2])
    gap = centres + (pen_axis @ brush.T).min(1) - (book_axis @ cover.T).max(1)
    require(np.all(gap[-SETTLE:] >= 20), "Incomplete extraction or insufficient gap")
    axis = pen[SETTLE - 1, :, 0]
    displacement = pos[:, 1] - pos[SETTLE - 1, 1]
    travel = displacement @ axis
    clear = np.flatnonzero(gap <= 0)[-1] + 1
    off_axis = np.linalg.norm(
        displacement[:clear] - travel[:clear, None] * axis, axis=1
    )
    require(travel[clear] >= 40 and off_axis.max() <= 12, "Not drawn along the shaft")
    require(
        (pen[:clear, :, 0] @ axis > np.cos(np.deg2rad(10))).all(),
        "Shaft turned under book",
    )
    # The left hand steadies first, and remains on the cover through release.
    left, right = [np.flatnonzero(t) for t in touches.T]
    require(len(left) and len(right), "Missing hand contact")
    require(
        left[0] < right[0] < clear < right[-1] < left[-1], "Wrong manipulation order"
    )
    require(touches[right[0] : right[-1] + 1, 0].all(), "Book released early")
    require(
        ((vertical[:, 2] > MIN_LOAD) & touches.all(1)).sum() >= RATE // 4,
        "No sustained coordinated extraction under load",
    )
    for j, side in enumerate(SIDES):
        start, end = WORK[side]
        active = loads[(start - 1) * 8 : end * 8, j]
        if j:
            require((active[:, 0] > MIN_LOAD).all(), "Lost thumb opposition")
            require(((active > MIN_LOAD).sum(1) >= 3).all(), "Lost multi-finger grasp")
        else:
            require((active.sum(1) > MIN_LOAD).all(), "Lost book support")
    low = pos[:, 1, 2] + (pen[:, 2] @ brush.T).min(1)
    tip = np.vstack([parts[key] for key in TIP])
    tip_height = pos[:, 1, 2] + (pen[:, 2] @ tip.T).min(1)
    require(tip_height.min() > 0, "Bristles hit the desk")
    require(low.min() >= -RIGID_MM, "Brush below desk")
    require(
        (pos[:, 0, 2] + (book[:, 2] @ cover.T).min(1)).min() >= -RIGID_MM,
        "Book below desk",
    )
    carried = (low > 2) & (vertical[:, 1] == 0) & touches[:, 1]
    require(not carried[:clear].any(), "Brush lifted too early")
    require(carried.sum() >= RATE // 6, "Missing lift beside book")
    require(not touches[-SETTLE:].any(), "Hands did not release objects")
    require((vertical[-SETTLE:, :2] > MIN_LOAD).all(), "Missing final desk support")
    require(
        (np.abs(pen[-SETTLE:, 2, 0]) < np.sin(np.deg2rad(2))).all(), "Brush not flat"
    )
    require((np.abs(low[-SETTLE:]) <= RIGID_MM).all(), "Brush floating")
    require(
        np.allclose(
            vertical[-SETTLE:, :2].mean(0), np.array([0.385, 0.043]) * 9.81, rtol=0.1
        ),
        "Incomplete desk load",
    )
    for j, key in enumerate(BODIES):
        shift = np.linalg.norm(pos[-SETTLE:, j] - pos[-1, j], axis=1)
        spin = Rotation.from_matrix(rot[-SETTLE:, j] @ rot[-1, j].T).magnitude()
        require(shift.max() <= 1 and spin.max() <= np.deg2rad(2), f"Unsettled {key}")
        metrics[key + "_settle_mm"] = float(shift.max())
    check_surfaces(relative, offset)
    return {
        **metrics,
        "final_gap_mm": float(gap[-SETTLE:].min()),
        "travel_mm": float(travel[-1]),
        "max_off_axis_mm": float(off_axis.max()),
        "cleared_at_step": int(clear + 1),
        "brush_lift_mm": float(low.max()),
        "min_tip_height_mm": float(tip_height.min()),
        "tip_contacts": 0,
        "settle_s": SETTLE / RATE,
    }


def verify(data):
    """Common entry point for the Viewer and the lossless substep replay."""
    require(
        data["task"] == TASK
        and data["rate_hz"] == RATE
        and tuple(data["body_order"]) == BODIES
        and np.allclose(data["origin_m"], ORIGIN),
        "Wrong trace schema",
    )
    rows = data["samples"]
    ticks = PHASES[-1][0]
    require(
        len(rows) == data["steps"] == 8 * ticks
        and len(data["frames"]) == data["ticks"] == data["plan_ticks"] == ticks
        and all(row["step"] == k for k, row in enumerate(rows, 1)),
        "Incomplete run",
    )
    links = frozenset(data["robot_links"])
    require(
        len(links) == 66 and links == expected_links(), "Incomplete robot reporting"
    )
    for key, mass in zip(BODIES, (0.385, 0.043), strict=True):
        require(
            np.isclose(data["masses_kg"][key], mass, atol=1e-6, rtol=0), "Wrong mass"
        )
        materials = [[0.25, 0.20, 0]]
        if key == "brushpen":
            materials.append([0.95, 0.85, 0])
        actual = np.asarray(data["material_properties"][key])
        require(
            actual.shape == (len(materials), 3)
            and np.allclose(actual, materials, atol=1e-6, rtol=0),
            "Unexpected material",
        )
    pos, rot = measure([r["poses"] for r in rows])
    loads, support, touches, depths = contact_history(rows, links, pos, rot)
    elbows = np.array([r["elbow_m"] for r in rows])
    require(np.isfinite(elbows).all(), "Invalid elbow height")
    safety = verify_motion(elbows.max(), depths, links)
    hands = np.array([r["hand_xyzw"] for r in rows])
    require(hands.shape == (len(rows), 2, 4), "Missing hand frames")
    posture = {}
    for j, side in enumerate(SIDES):
        posture[side] = verify_hand_posture(hands[:, j], side, min_down=0.25)
        posture[side]["working"] = verify_hand_posture(
            hands[:, j],
            side,
            touches[:, j],
            min_down=0.65,
        )
    metrics = check_path(pos, rot, support, touches, loads)
    return {**metrics, "safety": safety, "posture": posture, "steps": len(rows)}


def verify_mt(ticks, depth_mm, pressure, *, rate=30):
    """Require optical *and* pressure response on the same three fingertips."""
    tick = np.asarray(ticks)
    require(rate in (30, 60), "Invalid MT cadence")
    stride = 60 // rate
    require(
        np.array_equal(tick, np.arange(stride, PHASES[-1][0] + 1, stride)),
        "Missing MT frame",
    )
    depth = np.asarray(depth_mm)
    force = np.asarray(pressure)
    for value in (depth, force):
        require(
            value.shape == (len(tick), 2, 5)
            and np.isfinite(value).all()
            and (value >= 0).all(),
            "Invalid MT sample",
        )
    result = {}
    for j, side in enumerate(SIDES):
        first, last = WORK[side]
        mask = (tick >= first) & (tick <= last)
        d, p = depth[mask, j], force[mask, j]
        count = ((d > 0) & (p > 0)).sum(1)
        require(count.min() >= 3, f"Lost multi-finger MT response on {side}")
        result[side] = {
            "first_tick": first,
            "last_tick": last,
            "frames": int(mask.sum()),
            "min_digits": int(count.min()),
            "weakest_third_depth_mm": float(np.sort(d, axis=1)[:, -3].min()),
            "weakest_third_pressure": float(np.sort(p, axis=1)[:, -3].min()),
            "peak_depth_mm": d.max(0).tolist(),
            "peak_pressure": p.max(0).tolist(),
        }
    return result
