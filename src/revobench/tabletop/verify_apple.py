"""Physical evidence for the two-utensil apple transfer. Poses use tabletop mm, xyzw."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .safety import RIGID_MM, require, verify_hand_posture, verify_motion

TASK = "proposal_52_two_tools_apple"
MODELS = Path(__file__).parents[1] / "models"
ORIGIN = np.array([0, 0.60, 0.8225])
TOOLS = ("spoon", "spatula")
BODIES = ("plate", "apple", *TOOLS)
SIDES = ("left", "right")
DIGITS = ("thumb", "index", "middle", "ring", "little")
MASSES = (0.38, 0.120, 0.060, 0.066)
FRICTION = {
    "dish": (0.55, 0.45),
    "skin": (0.44, 0.36),
    "grip": (0.95, 0.85),
    "steel": (0.30, 0.25),
}
START = ((0, 60, 0.2), (0, -140, 36.15), (-195, -145, 10.1), (195, -145, 10.1))
YAW = (0, 0, -5, 185)
RATE = 480
SUBSTEPS = 8
REST = 2 * RATE


@lru_cache
def reporting_names():
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    return frozenset(
        p.GetName()
        for p in stage.GetPrimAtPath("/revotron_bimanual").GetChildren()
        if p.GetAttribute("physxContactReport:threshold").Get() == 0
    )


@lru_cache
def vertices(name):
    """Extrema of the original visual mesh, including the handle and the entire bowl."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / (TASK + ".usdc")))
    root = stage.GetPrimAtPath("/World/Objects/" + name)
    p = np.vstack(
        [np.array(m.GetAttribute("points").Get(), float) for m in root.GetChildren()]
    )
    return p[ConvexHull(p).vertices] * 1000


def lowest(pos, rot, name):
    v = vertices(name)
    return pos[:, 2] + np.concatenate(
        [(rot[i : i + 256, 2] @ v.T).min(1) for i in range(0, len(pos), 256)]
    )


def transit(pos, rot):
    """An uninterrupted elevated traverse, then a stationary apple in the moving plate frame."""
    require(len(pos) > REST, "Insufficient time to settle")
    require(np.linalg.norm(pos[0] - START, axis=1).max() < 1, "Wrong start")
    require(np.max(np.linalg.norm(pos[:, 0] - START[0], axis=1)) < 3, "Plate moved")
    require(np.all(rot[:, 0, 2, 2] > 0.99), "Plate tipped")
    require(
        np.linalg.norm(np.diff(pos, axis=0), axis=2).max() < 2, "Discontinuous motion"
    )
    height = lowest(pos[:, 1], rot[:, 1], "apple")
    require(height.min() >= -RIGID_MM, "Apple below table")
    elevated = np.flatnonzero(height >= 30)
    require(
        len(elevated) > 1 and np.all(np.diff(elevated) == 1), "No continuous 30 mm lift"
    )
    first, last = elevated[[0, -1]]
    travel = np.linalg.norm(pos[last, 1, :2] - pos[first, 1, :2])
    require(travel >= 150, "Transfer shorter than 150 mm")
    require(last < len(pos) - REST, "Two-second independent rest missing")
    # Full fruit silhouette inside the flat well, including its widest lobe.
    p, r = pos[-REST:], rot[-REST:]
    mesh = vertices("apple")
    final = mesh @ r[-1, 1].T + p[-1, 1]
    extent = drift = 0.0
    # Bound temporary storage when checking every vertex of the scanned hull.
    for start in range(0, REST, 32):
        section = slice(start, start + 32)
        pts = mesh @ r[section, 1].transpose(0, 2, 1) + p[section, 1, None]
        local = (pts - p[section, 0, None]) @ r[section, 0]
        extent = max(extent, np.linalg.norm(local[:, :, :2], axis=2).max())
        drift = max(drift, np.linalg.norm(pts - final, axis=2).max())
    require(
        extent <= 69 and np.all((height[-REST:] >= 1) & (height[-REST:] <= 6)),
        "Apple outside the plate well",
    )
    require(drift < 0.5, "Apple still moving in plate")
    return elevated, {
        "carry_steps": [int(first + 1), int(last + 1)],
        "peak_clearance_mm": float(height.max()),
        "minimum_carry_clearance_mm": float(height[elevated].min()),
        "transfer_mm": float(travel),
        "plate_extent_mm": float(extent),
        "rest_vertex_drift_mm": float(drift),
        "rest_seconds": REST / RATE,
    }


def audit_contacts(rows, links, pos, rot, elevated):
    """Normals point into actor zero. A proximity report never earns support credit."""
    steps = len(rows)
    known = links | set(BODIES) | {"desk"}
    depths = {}
    desk = np.zeros((steps, 4))
    force = np.zeros((steps, 2))
    support = np.zeros((steps, 2, 3))
    on_plate = np.zeros(steps, bool)
    touches = np.zeros_like(force, bool)
    engaged = np.zeros_like(touches)
    plate = np.zeros(steps)
    pads = np.zeros((steps, 2, 5))
    fingers = np.zeros_like(pads)
    for k, row in enumerate(rows):
        for a, b, kind, load, depth, *values in row["contacts"]:
            require(a in known and b in known and a != b, "Unknown contact pair")
            require(
                len(values) == 6
                and np.isfinite([load, depth, *values]).all()
                and load >= 0
                and (load > 0 or depth > 0)
                and kind in ("rigid", "soft"),
                "Invalid contact report",
            )
            key = (a, b, kind)
            depths[key] = max(depths.get(key, 0.0), depth)
            point = np.asarray(values[:3])
            n = np.asarray(values[3:])
            require(abs(n @ n - 1) < 1e-4, "Invalid normal")
            if a in links or b in links:
                if b in links:
                    a, b = b, a
                require(b != "apple", "Robot touched apple")
                require(b in TOOLS, "Robot touched another surface")
                j = TOOLS.index(b)
                require(
                    a.startswith(SIDES[j] + "_") and a.split("_")[1] in DIGITS,
                    "Incorrect hand on tool",
                )
                d = DIGITS.index(a.split("_")[1])
                local = rot[k, j + 2].T @ (point - pos[k, j + 2])
                require(-70.5 <= local[0] <= 66.5, "Grasp outside handle")
                engaged[k, j] = True
                fingers[k, j, d] += load
                if kind == "soft":
                    require(a.endswith("_DIP_Link"), "Invalid pad link")
                    pads[k, j, d] += load
                continue
            require(kind == "rigid", "Unexpected compliant object")
            if "desk" in (a, b):
                desk[k, BODIES.index(b if a == "desk" else a)] += load
                continue
            if "plate" in (a, b):
                on_plate[k] = True
            if b == "apple":
                a, b, n = b, a, -n
            if a != "apple":
                continue
            if b == "plate":
                plate[k] += load * n[2]
                continue
            j = TOOLS.index(b)
            local = rot[k, j + 2].T @ (point - pos[k, j + 2])
            require(local[0] >= 85, "Handle touched apple")
            touches[k, j] = True
            force[k, j] += load
            support[k, j] += load * n

    elbow = np.asarray([r["elbow_m"] for r in rows])
    require(np.isfinite(elbow).all(), "Invalid elbow")
    safety = verify_motion(elbow.max(), depths, links)
    require(
        np.all(desk[RATE // 2 : RATE] > 0) and not engaged[:RATE].any(),
        "Missing initial table support",
    )
    require(
        not desk[elevated, 1:].any() and not on_plate[elevated].any(),
        "External support during transfer",
    )
    require(
        np.all(force[elevated] > 0.005)
        and np.all(support[elevated, 1, 2] > 0)
        and np.all(support[elevated, 0, 0] > 0)
        and np.all(support[elevated, 1, 0] < 0),
        "Lost simultaneous spoon and spatula support",
    )
    require(
        np.all(plate[-REST:] > 0)
        and not touches[-REST:].any()
        and not desk[-REST:, 1].any(),
        "No independent apple rest on plate",
    )
    require(
        np.all(desk[-REST:, [0, 2, 3]] > 0) and not engaged[-REST:].any(),
        "Tools not parked and released",
    )
    return safety, touches, engaged, fingers, pads, force, support


def verify(data):
    """Apply the same checks in the Viewer and to the saved solver trace."""
    rows = data["samples"]
    n = len(rows)
    require(
        data["task"] == TASK
        and data["rate_hz"] == RATE
        and tuple(data["body_order"]) == BODIES
        and n
        == data["steps"]
        == SUBSTEPS * data["ticks"]
        == SUBSTEPS * data["plan_ticks"]
        and len(data["frames"]) == data["ticks"]
        and n > REST
        and all(r["step"] == k for k, r in enumerate(rows, 1)),
        "Incomplete 480 Hz trace",
    )
    links = frozenset(data["robot_links"])
    require(len(links) == 66 and links == reporting_names(), "Missing robot links")
    for name, mass, materials in zip(
        BODIES,
        MASSES,
        (("dish",), ("skin",), ("steel", "grip"), ("steel", "grip")),
        strict=True,
    ):
        require(
            np.isclose(data["masses_kg"][name], mass, rtol=0, atol=1e-6), "Wrong mass"
        )
        props = data["material_properties"][name]
        require(
            np.shape(props) == (len(materials), 3)
            and np.allclose(
                props, [[*FRICTION[m], 0] for m in materials], rtol=0, atol=1e-6
            ),
            "Wrong material",
        )
    poses = np.asarray([row["poses"] for row in rows], dtype=float)
    require(
        poses.shape == (n, 4, 7)
        and np.isfinite(poses).all()
        and np.allclose(np.linalg.norm(poses[..., 3:], axis=-1), 1, atol=1e-5),
        "Invalid poses",
    )
    pos = poses[..., :3]
    rot = (
        Rotation.from_quat(poses[..., 3:].reshape(-1, 4))
        .as_matrix()
        .reshape(n, 4, 3, 3)
    )
    raised, metrics = transit(pos, rot)
    safety, touches, engaged, fingers, pads, force, support = audit_contacts(
        rows, links, pos, rot, raised
    )
    action = np.flatnonzero(touches.any(1))
    work = slice(action[0], action[-1] + 1)
    q = np.asarray([row["hand_xyzw"] for row in rows])
    palms = np.asarray([row["palms_m"] for row in rows])
    require(
        q.shape == (n, 2, 4) and palms.shape == (n, 2, 3) and np.isfinite(palms).all(),
        "Missing measured hands",
    )
    require(
        (palms[-REST:, :, 2] > ORIGIN[2] + 0.2).all()
        and np.linalg.norm(palms[-1] - palms[0], axis=1).max() < 0.01,
        "Arms not withdrawn",
    )
    posture = {}
    for j, side in enumerate(SIDES):
        verify_hand_posture(q[:, j], side)
        posture[side] = verify_hand_posture(
            q[:, j],
            side,
            engaged[:, j],
            tool_axes=rot[:, j + 2, :, 0],
            min_down=0.5,
            min_inward=None,
            min_web_cos=0.5,
            max_pitch_deg=45,
        )
        require(np.all(rot[engaged[:, j], j + 2, 2, 2] > 0.5), "Tool inverted")
        h = lowest(pos[:, j + 2], rot[:, j + 2], TOOLS[j])
        require(
            h[: work.start].max() > 10 and np.all(h[raised] > 0.5), "Tool not lifted"
        )
        require(
            np.linalg.norm(pos[-1, j + 2] - START[j + 2]) < 55,
            "Tool not returned to desk",
        )
    require(
        np.all(fingers[work, :, 0] > 0.005)
        and np.all((fingers[work] > 0.005).sum(2) >= 3),
        "Missing opposing three-finger grip",
    )
    require(
        np.all((pads[work] > 0.005).sum(2) >= 3), "Missing three loaded fingertip pads"
    )
    return {
        **metrics,
        "safety": safety,
        "hand_posture": posture,
        "robot_apple_contacts": 0,
        "work_steps": [int(work.start + 1), int(work.stop)],
        "dual_support_steps": len(raised),
        "min_tool_load_N": force[raised].min(axis=0).tolist(),
        "mean_vertical_load_N": support[raised, :, 2].mean(axis=0).tolist(),
        "min_inward_load_N": (support[raised, :, 0] * [1, -1]).min(axis=0).tolist(),
        "min_loaded_fingers": (fingers[work] > 0.005).sum(2).min(0).tolist(),
        "min_loaded_pads": (pads[work] > 0.005).sum(2).min(0).tolist(),
    }


def verify_mt(samples, regions, result, ticks):
    """Check synchronized, unscaled depth and pressure on the same three fingers."""
    require(
        len(samples) == ticks
        and all(
            r["tick"] == i
            and r["step"] == i * SUBSTEPS
            and r["sensor_ticks"] == [i, i]
            and 0 <= r["matrix_error"] < 2e-6
            for i, r in enumerate(samples, 1)
        ),
        "MT frame or pose out of sync",
    )
    a, b = result["work_steps"]
    require(1 <= a < b <= ticks * SUBSTEPS, "Invalid MT window")
    work = slice((a - 1) // SUBSTEPS, (b + SUBSTEPS - 1) // SUBSTEPS)
    summary = {
        "lag_frames": 0,
        "ticks": ticks,
        "work_ticks": [work.start + 1, work.stop],
        "matrix_error_max": max(r["matrix_error"] for r in samples),
    }
    for side, name in zip(SIDES, TOOLS, strict=True):
        require(
            all(row[side]["targets"] == ["/World/Objects/" + name] for row in samples),
            "Wrong MT target",
        )
        labels = np.asarray(regions[side])
        depth = np.asarray([row[side]["depth_mm"] for row in samples])
        pressure = np.asarray([row[side]["pressure"] for row in samples])
        marker = np.asarray([row[side]["marker_mm"] for row in samples])
        require(
            labels.shape == (451,)
            and pressure.shape == (ticks, 451)
            and depth.shape == marker.shape == (ticks, 5)
            and all(
                np.isfinite(v).all() and np.all(v >= 0)
                for v in (pressure, depth, marker)
            ),
            "Invalid MT readings",
        )
        peaks = []
        for digit in DIGITS:
            mask = labels == digit + "_tip"
            require(mask.any(), "Missing fingertip region")
            peaks.append(pressure[:, mask].max(1))
        tip = np.column_stack(peaks)
        count = ((tip[work] > 0) & (depth[work] > 0.15)).sum(1)
        require(count.min() >= 3, f"Fewer than three active MT fingers on {side}")
        summary[side] = {
            "min_fingers": int(count.min()),
            "peak_mm": float(depth.max()),
            "peak_pressure": float(tip.max()),
        }
    return summary
