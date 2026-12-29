"""Check individual blows using measured 480 Hz samples, independent of skill labels."""

import numpy as np
from scipy.spatial.transform import Rotation

from .tabletop.safety import require

RATE = 480
LOAD = 0.005


def face_contact(point, direction, face, normal, top):
    """Both the flat part of the scanned striking face and the nail crown."""
    delta = point - face
    cap = point - top
    return (
        abs(delta @ normal) <= 0.002
        and np.linalg.norm(delta) <= 0.0185
        and np.linalg.norm(cap[:2]) <= 0.0105
        and abs(cap[2]) <= 0.002
        and abs(direction[2]) >= 0.92
        and normal[2] < -0.96
    )


def strikes(depth, force, face, top, palm, loads, on_face):
    """Require a new backswing and a centred, short impulse for each advance."""
    depth, force, face, top, palm, loads, on_face = map(
        np.asarray, (depth, force, face, top, palm, loads, on_face)
    )
    for data, shape in (
        (depth, ()),
        (force, ()),
        (face, (3,)),
        (top, (3,)),
        (palm, (4,)),
        (loads, (5,)),
        (on_face, ()),
    ):
        require(
            data.shape == (len(depth), *shape) and np.isfinite(data).all(),
            "Invalid strike trace",
        )
    hits = np.flatnonzero(force > LOAD)
    require(len(hits) > 0, "No hammer impact")
    require(on_face[hits].all(), "Contact outside the striking face or nail crown")
    require(
        np.max(abs(depth[: hits[0]]), initial=0) <= 0.00025, "Nail moved before impact"
    )

    blows = []
    last = 0
    for group in np.split(hits, np.flatnonzero(np.diff(hits) > 8) + 1):
        a, b = int(group[0]), int(group[-1])
        require(a - last >= RATE // 4, "Missing backswing")
        require(b - a < 0.13 * RATE, "Sustained pressure on the nail")
        approach = (face[a - 5] - face[a - 1]) * (RATE / 4)
        require(approach[2] >= 0.45, "Slow press instead of a blow")
        offset = np.linalg.norm((face[a - 1] - top[a - 1])[:2])
        require(offset <= 0.008, "Glancing blow")
        windup = max(last, a - RATE // 2)
        j = windup + np.argmax(face[windup:a, 2])
        rise = face[j, 2] - top[j, 2]
        before, after = Rotation.from_quat(palm[[j, a]])
        turn = np.degrees((before.inv() * after).magnitude())
        require(rise >= 0.080 and turn >= 15, "Missing lift or wrist rotation")
        require(
            np.all(np.median(loads[j : a + 1], axis=0) > 0.1), "Incomplete power grip"
        )
        peak = force[group].max()
        impulse = force[group].sum() / RATE
        require(peak >= 12 and impulse >= 0.10, "Insufficient impact")
        travel = depth[b] - depth[a - 1]
        loaded = (depth[group] - depth[group - 1]).sum()
        require(
            travel >= 0.008 and loaded >= 0.9 * travel,
            "Drive was not coupled to impact",
        )
        require(np.ptp(depth[last:a]) <= 0.00025, "Nail travelled between blows")
        blows.append(
            {
                "first": a,
                "last": b,
                "offset_mm": float(offset * 1000),
                "speed_m_s": float(approach[2]),
                "wrist_swing_deg": float(turn),
                "rise_mm": float(rise * 1000),
                "peak_n": float(peak),
                "impulse_ns": float(impulse),
                "travel_mm": float(1000 * travel),
                "loaded_mm": float(1000 * loaded),
            }
        )
        last = b

    require(len(blows) >= 2, "Need separate seating blows")
    require(
        len(depth) - last >= RATE // 4 and np.ptp(depth[last:]) <= 0.00025,
        "Nail coasted after release",
    )
    require(
        depth[-1] >= 0.050 and face[-1, 2] - top[-1, 2] > 0.08,
        "Nail not driven or tool not clear",
    )
    return blows
