"""Audit a tube exchange from 480 Hz PhysX reports, independent of phase labels."""

from collections import defaultdict
from functools import lru_cache
from math import isfinite
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .safety import RIGID_MM, require, verify_hand_posture, verify_motion

TASK = "proposal_27_reindex_tubes"
BODIES = ("rack", "ruby", "amber", "azure")
DIGITS = ("thumb", "index", "middle", "ring", "little")
PADS = {f"right_{d}_DIP_Link": i for i, d in enumerate(DIGITS)}
RATE = 480
SUBSTEPS = 8
SEAT = 12.0
DECK = 76.0
LENGTH = 128.0
RADIUS = 11.0
HOLES = np.array([[-111, 0], [-37, 0], [37, 0], [111, 0]])
MOVES = (("ruby", 0, 3), ("azure", 2, 0), ("ruby", 3, 2))
LOAD = 0.005
SETTLE = RATE // 2


@lru_cache
def expected_links():
    from pxr import Usd

    path = Path(__file__).parents[1] / "models" / "tabletop_revotron_physics.usdc"
    stage = Usd.Stage.Open(str(path))
    return frozenset(
        link.GetName()
        for link in stage.GetPrimAtPath("/revotron_bimanual").GetChildren()
        if link.GetAttribute("physxContactReport:threshold").Get() == 0
    )


def _calibration(trace):
    require(
        trace["task"] == TASK
        and tuple(trace["bodies"]) == BODIES
        and trace["rate_hz"] == RATE,
        "Wrong scene or time base",
    )
    require(
        len(trace["robot_links"]) == 66
        and frozenset(trace["robot_links"]) == expected_links(),
        "Incomplete robot link reports",
    )
    for key in BODIES:
        mass = 0.54 if key == "rack" else 0.029
        materials = [[0.28, 0.23, 0.0]]
        if key != "rack":
            materials.append([0.95, 0.85, 0.0])
        measured = np.asarray(trace["materials"][key])
        require(
            abs(trace["masses_kg"][key] - mass) < 1e-6
            and measured.shape == np.shape(materials)
            and np.allclose(measured, materials, atol=1e-6, rtol=0),
            "Wrong mass or materials for " + key,
        )


def _norm(x):
    return np.linalg.norm(x, axis=-1)


def _poses(samples):
    data = np.array([s["poses"] for s in samples], dtype=float)
    require(
        data.shape == (len(samples), 4, 7)
        and np.isfinite(data).all()
        and np.allclose(_norm(data[..., 3:]), 1.0, atol=1e-5),
        "Invalid rigid body transforms",
    )
    p = 1000 * data[..., :3]
    r = (
        Rotation.from_quat(data[..., 3:].reshape(-1, 4))
        .as_matrix()
        .reshape(-1, 4, 3, 3)
    )
    inv = r[:, 0].transpose(0, 2, 1)
    bases = np.einsum("nij,nkj->nki", inv, p[:, 1:] - p[:, :1])
    axes = np.einsum("nij,nkj->nki", inv, r[:, 1:, :, 2])
    tilt = np.rad2deg(np.arccos(r[:, 1:, 2, 2].clip(-1, 1)))
    # Include the far ends of the rack and both ends of the witness. Rotating
    # either one around a stationary origin must not hide a displacement.
    rack = np.array(
        [[x, y, z] for x in (-148, 148) for y in (-37, 37) for z in (0, DECK)]
    )
    corners = p[:, :1] + rack @ inv
    rack_drift = _norm(corners - corners[0]).max()
    witness = p[:, 2:3] + np.array([0, LENGTH])[None, :, None] * r[:, 2:3, :, 2]
    drift = _norm(witness - witness[0]).max()
    require(rack_drift <= 20, "Rack moved more than 20 mm")
    require(drift < 5, "Witness moved 5 mm or more")
    require(tilt.max() <= 10, "Tube tilt exceeds 10 degrees")
    require((axes[..., 2] > 0).all(), "Rack inverted")
    require(_norm(np.diff(p, axis=0)).max() < 2, "Discontinuous body motion")
    return (
        p,
        r,
        bases,
        axes,
        {
            "rack_drift_mm": float(rack_drift),
            "witness_drift_mm": float(drift),
            "tilt_max_deg": tilt.max(0).tolist(),
            "tilt_final_deg": tilt[-1].tolist(),
        },
    )


def _contacts(samples, p, r):
    depth = defaultdict(float)
    pads = np.zeros((len(samples), 3, 5))
    touched = np.zeros((len(samples), 3), dtype=bool)
    support = np.zeros((len(samples), 4))
    fingers = []
    for i, row in enumerate(samples):
        require(row["step"] == i + 1, "Missing PhysX substep")
        for a, b, ca, cb, kind, force, d, x, y, z, nx, ny, nz in row["contacts"]:
            require(
                force >= 0
                and isfinite(force)
                and isfinite(d)
                and isfinite(x + y + z)
                and abs(nx * nx + ny * ny + nz * nz - 1) < 1e-3,
                "Invalid contact report",
            )
            if force < 1e-6 and d <= 0:
                continue
            pair = a, b, kind
            depth[pair] = max(depth[pair], d)
            if a in BODIES[1:] or a == "desk":
                a, b, ca, cb, nz = b, a, cb, ca, -nz
            if a == "rack" and b == "desk":
                if nz > 0.9:
                    support[i, 0] += force
            elif a == "rack" and b in BODIES:
                if ca == "foot_0" and cb == "round_0" and nz < -0.9:
                    support[i, BODIES.index(b)] += force
            else:
                require(
                    a in PADS and b in ("ruby", "azure") and kind == "soft",
                    f"Unexpected contact: {a} / {b}",
                )
                slot = BODIES.index(b)
                touched[i, slot - 1] = True
                pads[i, slot - 1, PADS[a]] += force
                fingers.append((i, slot, x, y, z))

    require(fingers, "Missing grasp reports")
    points = np.asarray(fingers)
    i, slot = points[:, :2].astype(int).T
    # Discrete collision detection builds its manifold at the beginning of
    # the solver step, before integration of the reported impulse.
    prev = np.maximum(i - 1, 0)
    local = np.einsum("nji,nj->ni", r[prev, slot], 1000 * points[:, 2:] - p[prev, slot])
    radius = _norm(local[:, :2])
    require(
        np.all((local[:, 2] >= DECK - SEAT) & (local[:, 2] < 119.5))
        and np.all(abs(radius - RADIUS) <= RIGID_MM),
        "Grip outside exposed barrel",
    )
    return depth, pads, touched, support


def _transfer(base, axis, pad, floor, start, stop, src, dst):
    """Locate both deck crossings and the interval without support in the source data."""
    # The full enclosing cylinder is conservative for the rounded bottom.
    low = base[:, 2] - RADIUS * _norm(axis[:, :2])
    clear = np.flatnonzero(low > DECK)
    require(
        len(clear) > 1 and np.all(np.diff(clear) == 1), "Missing complete extraction"
    )
    up, down = clear[0], clear[-1]
    source = _norm(base[:, :2] - HOLES[src])
    target = _norm(base[:, :2] - HOLES[dst])
    before = source[: up + 1].max()
    after = target[down:].max()
    require(before < 4, "Lateral motion before complete extraction")
    require(after < 4, "Lateral motion during insertion")
    # A short lift cannot clear the tops of the other tubes. Require one
    # high crossing, including over the witness, then a vertical descent.
    moving = np.flatnonzero((source >= 4) & (target >= 4))
    require(
        len(moving) and up < moving[0] <= moving[-1] < down, "Missing high transfer"
    )
    traverse = slice(moving[0], moving[-1] + 1)
    clearance = low[traverse].min() - (SEAT + LENGTH)
    require(
        clearance > 0 and np.abs(base[traverse, 1]).max() < 4,
        "Low or off-axis transfer",
    )
    require(np.ptp(base[traverse, 2]) < 4, "Transfer not level")
    # Surface contact with the actual foot under load, not just a low pose.
    supported = np.flatnonzero((floor > LOAD) & (np.abs(base[:, 2] - SEAT) <= RIGID_MM))
    left, right = supported[supported < up], supported[supported > down]
    require(len(left) and len(right), "Tube not lifted from and returned to the base")
    lift, land = left[-1], right[0]
    require(np.max(base[land:, 2]) <= SEAT + RIGID_MM, "Released before seating")
    force = pad[lift : land + 1]
    require(np.all(force[:, :3] > LOAD), "Lost three-finger grip")
    require(np.all(_norm(np.diff(base, axis=0)) < 2), "Discontinuous transfer")
    return {
        "from": src + 1,
        "to": dst + 1,
        "contact_steps": [int(start + 1), int(stop)],
        "carry_steps": [int(start + lift + 1), int(start + land + 1)],
        "clear_steps": [int(start + up + 1), int(start + down + 1)],
        "extraction_offset_mm": float(before),
        "insertion_offset_mm": float(after),
        "high_clearance_mm": float(clearance),
        "min_pad_N": force[:, :3].min(0).tolist(),
    }


def verify(trace):
    _calibration(trace)
    samples = trace["samples"]
    require(
        len(samples) == trace["ticks"] * SUBSTEPS == trace["plan_ticks"] * SUBSTEPS
        and len(samples) > SETTLE,
        "Incomplete run",
    )
    p, r, base, axis, metrics = _poses(samples)
    palm = np.array([s["palm"] for s in samples])
    elbow = np.array([s["elbow_m"] for s in samples])
    require(
        np.isfinite(palm).all() and np.isfinite(elbow).all(), "Invalid arm evidence"
    )
    posture = verify_hand_posture(palm[:, 3:], "right")
    depths, pads, touched, support = _contacts(samples, p, r)
    safety = verify_motion(elbow.max(), depths, expected_links())
    # Count visits by actual contacts. Keep any internal interruption in
    # the load arrays so that even a single dropped substep fails the grip.
    times = np.flatnonzero(touched.any(1))
    visits = np.split(times, np.flatnonzero(np.diff(times) > SUBSTEPS) + 1)
    require(len(visits) == 3, "Expected three transfers")
    slots = [0, 1, 2]
    expected = np.broadcast_to(HOLES[:3], base[..., :2].shape).copy()
    held = np.zeros_like(touched)
    moves = []
    prev = 0
    for visit, (name, src, dst) in zip(visits, MOVES, strict=True):
        start, stop = int(visit[0]), int(visit[-1]) + 1
        tube = BODIES.index(name) - 1
        require(
            start - prev >= RATE // 5
            and slots[tube] == src
            and dst not in slots
            and touched[visit, tube].all()
            and touched[visit].sum() == len(visit),
            "Wrong tube, occupied destination or missing release",
        )
        require(
            np.all(support[start - SUBSTEPS : start, tube + 1] > LOAD),
            "Unseated pickup",
        )
        section = slice(start, stop)
        held[section, tube] = True
        moves.append(
            {
                "tube": name,
                **_transfer(
                    base[section, tube],
                    axis[section, tube],
                    pads[section, tube],
                    support[section, tube + 1],
                    start,
                    stop,
                    src,
                    dst,
                ),
            }
        )
        expected[stop:, tube] = HOLES[dst]
        slots[tube] = dst
        prev = stop

    idle = ~held
    require(
        (_norm(base[..., :2] - expected)[idle] < 4).all()
        and (np.abs(base[..., 2] - SEAT)[idle] <= RIGID_MM).all(),
        "Wrong hole or unseated tube",
    )
    require(len(samples) - prev >= SETTLE, "Missing hands-off settling period")
    require(np.all(support[-SETTLE:] > LOAD), "Missing final base or table support")
    tips = p[:, 1:] + LENGTH * r[:, 1:, :, 2]
    points = np.concatenate((p, tips), axis=1)
    motion = _norm(points[-SETTLE:] - points[-1]).max()
    require(motion < 0.5, "Objects still moving")
    return {
        **metrics,
        "transfers": moves,
        "final_holes": dict(zip(BODIES[1:], [i + 1 for i in slots], strict=True)),
        "settle_motion_mm": float(motion),
        "settle_support_N": support[-SETTLE:].mean(0).tolist(),
        "safety": safety,
        "posture": posture,
    }


def verify_mt(ticks, transfers, readings):
    """Audit the native panel readings at the same two-tick cadence as the MP4."""
    require(
        ticks > 0
        and ticks % 2 == 0
        and [r["tick"] for r in readings] == list(range(2, ticks + 1, 2))
        and all(r["sensor_step"] == SUBSTEPS * r["tick"] for r in readings),
        "Missing or delayed MT frame",
    )
    values = np.array([[r["depth_mm"], r["pressure"]] for r in readings])
    require(
        values.shape == (len(readings), 2, len(DIGITS))
        and np.isfinite(values).all()
        and (values >= 0).all(),
        "Invalid MT readings",
    )
    steps = np.arange(2, ticks + 1, 2) * SUBSTEPS
    results = []
    for move in transfers:
        first, last = move["carry_steps"]
        active = values[(steps >= first) & (steps <= last)]
        require(
            len(active) and (active[:, :, :3] > 0).all(),
            "Missing three-finger MT contact",
        )
        results.append(
            {
                "frames": len(active),
                "min_depth_mm": active[:, 0, :3].min(0).tolist(),
                "min_pressure": active[:, 1, :3].min(0).tolist(),
            }
        )
    return results
