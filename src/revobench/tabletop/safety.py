"""Check the actual collision reports from a Public tabletop Manipulation.

All heights are in metres and contact separations are in millimetres. For a
tabletop reach the elbows should stay below the RevoTron shoulder pivots.
The 0.5 mm hard-surface budget is twice the task's 0.25 mm contact offset.
It is a task acceptance tolerance, not a solver parameter or a pad depth limit.
"""

from math import isfinite

SHOULDER_M = 1.27
RIGID_MM = 0.5


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def reporting_links(robot):
    """Fail closed if the private simulation stage lacks whole-arm reporting."""
    from pxr import UsdUtils

    from ..physics import BODY

    stage = UsdUtils.StageCache.Get().Find(robot.sid)
    base = stage.GetPrimAtPath(BODY)
    root = base.GetChild("root_joint")
    require(
        root.GetAttribute("physxArticulation:enabledSelfCollisions").Get(),
        "Robot self-collisions are disabled",
    )
    links = frozenset(robot.meta.link_names)
    for name in links:
        link = base.GetChild(name)
        require(
            link
            and "PhysxContactReportAPI" in link.GetAppliedSchemas()
            and link.GetAttribute("physxContactReport:threshold").Get() == 0.0,
            f"Missing PhysX contact reports for {name}",
        )
    return links


def verify_motion(
    max_elbow, pair_depth, robot_links, *, elbow_m=SHOULDER_M, rigid_mm=RIGID_MM, worktops=("desk",)
):
    """Check all observed pairs, including the arms, wrists and both hands.

    A pair is recorded on a compressive impulse or an actual overlap, not
    merely because surfaces came within the solver's contact offset.
    """
    require(
        isfinite(max_elbow) and 0 < max_elbow <= elbow_m,
        f"Elbow height outside workspace: {max_elbow} m",
    )
    require(bool(pair_depth) and bool(robot_links), "Missing contact evidence")
    depths = {"soft": 0.0, "rigid": 0.0}
    for (a, b, kind), depth in pair_depth.items():
        require(kind in depths and isfinite(depth) and depth >= 0, "Invalid contact depth")
        depths[kind] = max(depths[kind], float(depth))
        first, second = a in robot_links, b in robot_links
        require(not (first and second), f"Robot self-collision: {a} / {b}")
        require(
            not ((first and b in worktops) or (second and a in worktops)),
            f"Robot hit the table: {a} / {b}",
        )
        require(
            kind != "rigid" or depth <= rigid_mm, f"Rigid penetration: {a} / {b} ({depth:.4f} mm)"
        )
    return {
        "elbow_max_m": float(max_elbow),
        "elbow_limit_m": elbow_m,
        "rigid_max_mm": depths["rigid"],
        "rigid_limit_mm": rigid_mm,
        "soft_max_mm": depths["soft"],
        "robot_links_reporting": len(robot_links),
        "robot_self_contacts": 0,
        "robot_table_contacts": 0,
    }


def verify_hand_posture(
    hand_xyzw,
    side,
    mask=None,
    *,
    tool_axes=None,
    min_down=0.0,
    min_overhand=0.25,
    min_inward=0.7,
    min_web_cos=0.0,
    max_pitch_deg=None,
):
    """Audit ergonomic tabletop hand orientation from measured hand_base_link xyzw quaternions.

    In the RevoTron hand base frame, +X points out through the palm pad, and
    the vector from little finger toward index/thumb-web is -Y on the left hand
    and +Y on the right hand.
    """
    import numpy as np
    from scipy.spatial.transform import Rotation

    require(side in ("left", "right"), f"Unknown hand side: {side}")
    q = np.asarray(hand_xyzw, dtype=float)
    require(
        q.ndim == 2
        and q.shape[1] == 4
        and len(q) > 0
        and np.isfinite(q).all()
        and np.allclose(np.linalg.norm(q, axis=1), 1.0, atol=1e-5),
        f"Invalid {side} hand orientations",
    )
    if mask is None:
        active = np.ones(len(q), dtype=bool)
    else:
        active = np.asarray(mask, dtype=bool)
        require(active.shape == (len(q),) and active.any(), f"Empty {side} posture window")

    sign = -1.0 if side == "left" else 1.0
    mats = Rotation.from_quat(q[active]).as_matrix()
    palms = mats[:, :, 0]
    web = mats[:, :, 1] * sign
    down = -palms[:, 2]
    inward = -sign * palms[:, 0]

    require(np.all(down >= min_down), f"Palm turned up on {side} hand")
    if min_overhand is not None or min_inward is not None:
        ok = np.zeros(len(down), dtype=bool)
        if min_overhand is not None:
            ok |= down >= min_overhand
        if min_inward is not None:
            ok |= inward >= min_inward
        require(ok.all(), f"Unnatural wrist roll on {side} hand")

    metrics = {
        "max_palm_z": float(-down.min()),
        "min_down": float(down.min()),
        "max_inward": float(inward.max()),
    }

    if tool_axes is not None:
        axes = np.asarray(tool_axes, dtype=float)
        require(
            axes.shape == (len(q), 3)
            and np.isfinite(axes).all()
            and np.allclose(np.linalg.norm(axes[active], axis=1), 1.0, atol=1e-4),
            f"Invalid tool axes for {side} hand",
        )
        heads = axes[active]
        toward = (web * heads).sum(axis=1)
        require(np.all(toward > min_web_cos), f"Thumb web points away from working end on {side} hand")
        pitch_deg = np.rad2deg(np.arcsin(np.clip(np.abs(heads[:, 2]), 0.0, 1.0)))
        if max_pitch_deg is not None:
            require(
                np.all(pitch_deg <= max_pitch_deg),
                f"Tool pitch exceeds {max_pitch_deg:.1f} deg on {side} hand",
            )
        metrics["min_web_cos"] = float(toward.min())
        metrics["max_pitch_deg"] = float(pitch_deg.max())

    return metrics
