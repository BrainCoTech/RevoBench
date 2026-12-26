"""Measure the L and the two scans in the frame of the narrowest opening (mm)."""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .safety import RIGID_MM, require, verify_hand_posture, verify_motion

TASK = "proposal_28_extract_l_piece"
MODELS = Path(__file__).parents[1] / "models"
BODIES = ("l_piece", "book", "tea_box")
MASSES = (0.060, 0.600, 0.300)
DIGITS = ("thumb", "index", "middle", "ring", "little")
ORIGIN = np.array([0.135, 0.50, 0.8225])
YAW = -10.0
BASIS = Rotation.from_euler("z", YAW, degrees=True).as_matrix()
START = (154, -3)
GOAL = (-158, -3)
TARGET = (-158, -35)
HALF_SIZE = (77, 64)
HZ = 480
SUBSTEPS = 8


@lru_cache
def geometry():
    """Use actual surface vertices. A projection reaches its extrema on the hull."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / f"{TASK}.usdc"))
    parts = {}
    initial = []
    for name in BODIES:
        prim = stage.GetPrimAtPath("/World/Objects/" + name)
        start = np.asarray(prim.GetAttribute("xformOp:transform").Get())
        require(np.allclose(start[:3, :3], BASIS.T), "Wrong initial orientation")
        initial.append((start[3, :3] - ORIGIN) @ BASIS * 1000)
        for mesh in prim.GetChildren():
            v = np.asarray(mesh.GetAttribute("points").Get(), float) * 1000
            parts[mesh.GetName() if name == "l_piece" else name] = v[ConvexHull(v).vertices]
    arms = np.vstack([parts["arm_sole"], parts["arm_grip"]])
    foot = np.vstack([parts["foot_sole"], parts["foot_grip"]])
    piece = np.vstack([arms, foot])
    return (
        np.array(initial),
        (piece, parts["book"], parts["tea_box"]),
        np.ptp(arms[:, 1]),
        len(arms),
    )


def opening(pos, rot):
    initial, meshes, arm, _ = geometry()
    ends = []
    shifts, depths = {}, {}
    for j, name in enumerate(BODIES[1:], 1):
        vertices = meshes[j]
        ref = initial[j] + vertices
        limits = np.empty(len(pos))
        shift, floor = 0.0, np.inf
        for start in range(0, len(pos), 256):
            span = slice(start, start + 256)
            pts = vertices @ rot[span, j].transpose(0, 2, 1) + pos[span, j, None]
            shift = max(shift, np.linalg.norm(pts - ref, axis=-1).max())
            floor = min(floor, pts[:, :, 2].min())
            limits[span] = (np.max if j == 1 else np.min)(pts[:, :, 1], axis=1)
        require(shift <= 10, f"{name} moved over 10 mm")
        require(floor >= -RIGID_MM, f"{name} below desk")
        shifts[name], depths[name] = float(shift), float(floor)
        ends.append(limits)
    gap = ends[1] - ends[0]
    width = np.ptp(meshes[0][:, 1])
    require(np.all((arm < gap) & (gap < width)), "Gap must block a straight push")
    return ends, {
        "arm_width_mm": float(arm),
        "envelope_mm": float(width),
        "gap_mm": [float(gap.min()), float(gap.max())],
        "obstacle_shift_mm": shifts,
        "scan_lowest_mm": depths,
    }


def section_clearance(vertices, crossing, ends):
    """Intersect each leg separately with x=0. Never fill the empty notch of the L."""
    floor, ceiling = ends
    margin = np.inf
    for leg in vertices:
        # The two radius profiles and the straight section form a convex leg.
        hull = ConvexHull(leg[0])
        faces = hull.simplices
        edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        i, j = np.unique(np.sort(edges, axis=1), axis=0).T
        for begin in range(0, len(crossing), 256):
            group = crossing[begin : begin + 256]
            x = leg[group, :, 0]
            t, edge = np.where((x[:, i] * x[:, j] <= 0) & (x[:, i] != x[:, j]))
            if not len(t):
                continue
            step = group[t]
            a, b = leg[step, i[edge]], leg[step, j[edge]]
            y = a[:, 1] - a[:, 0] * (b[:, 1] - a[:, 1]) / (b[:, 0] - a[:, 0])
            margin = min(margin, (y - floor[step]).min(), (ceiling[step] - y).min())
    require(np.isfinite(margin) and margin >= 0, "L crossed outside the gap")
    return float(margin)


def passage(pos, rot, ends):
    initial, meshes, _, split = geometry()
    points = meshes[0] @ rot[:, 0].transpose(0, 2, 1) + pos[:, 0, None]
    low, high = points.min(axis=1), points.max(axis=1)
    z = low[:, 2]
    require(z.min() >= -RIGID_MM and z.max() <= 30, "L height outside tabletop band")
    require(np.linalg.norm(pos[0, 0] - initial[0]) < 1 and low[0, 0] > 0, "Wrong start")
    require(np.max(np.linalg.norm(np.diff(points, axis=0), axis=2)) < 2, "Discontinuous motion")
    crossing = np.flatnonzero((low[:, 0] <= 0) & (high[:, 0] >= 0))
    require(len(crossing) and high[-1, 0] < 0, "L did not fully clear the gap")
    require(np.all(np.diff(crossing) == 1), "Incomplete passage")
    yaw = np.rad2deg(np.unwrap(np.arctan2(rot[:, 0, 1, 0], rot[:, 0, 0, 0])))
    turn = np.ptp(yaw[crossing])
    require(turn > 30, "No turn in the gap")
    require(np.abs(yaw[[0, -1]]).max() < 5, "Long arm not straight at start or finish")
    require(np.min(rot[:, 0, 2, 2]) > np.cos(np.deg2rad(10)), "L tipped up")
    require(np.min(z[crossing]) > 0, "L dragged on desk")
    margin = section_clearance((points[:, :split], points[:, split:]), crossing, ends)
    # The book is lower than the 30 mm travel limit. Check the high edge of
    # the sole too, so a tilted foot cannot pass above the lower obstacle.
    underside = points[crossing][:, meshes[0][:, 2] == 0, 2].max(1)
    book_top = pos[crossing, 1, 2] + (rot[crossing, 1, 2] @ meshes[1].T).max(1)
    require(np.all(underside < book_top), "L passed above the book")
    rest = points[-HZ // 2 :]
    require(np.all(np.abs(rest[:, :, :2] - TARGET) <= HALF_SIZE), "L outside target")
    settle = np.max(np.linalg.norm(rest - rest[-1], axis=2))
    require(settle < 0.5 and np.max(z[-HZ // 2 :]) <= 0.5, "L did not settle")
    airborne = np.flatnonzero(z > 0.5)
    require(
        len(airborne) > 0 and airborne[0] < crossing[0] and airborne[-1] > crossing[-1],
        "Missing lift before passage or exit before placement",
    )
    held = np.zeros(len(pos), dtype=bool)
    held[airborne[0] : airborne[-1] + 1] = True
    return held, {
        "crossing_steps": [int(crossing[0] + 1), int(crossing[-1] + 1)],
        "lift_steps": [int(airborne[0] + 1), int(airborne[-1] + 1)],
        "peak_height_mm": float(z.max()),
        "lowest_mm": float(z.min()),
        "crossing_min_height_mm": float(z[crossing].min()),
        "turn_deg": float(turn),
        "highest_sole_in_gap_mm": float(underside.max()),
        "throat_margin_mm": margin,
        "settled_motion_mm": float(settle),
        "goal_margin_mm": float((HALF_SIZE - np.abs(rest[:, :, :2] - TARGET)).min()),
        "last_vertex_x_mm": float(high[-1, 0]),
        "final_yaw_deg": float(yaw[-1]),
    }


def check_contacts(contacts, names, links, held, rot):
    pairs = defaultdict(float)
    reports = np.zeros((len(held), 5))
    desk = np.zeros((len(held), 3))
    pads = [f"right_{digit}_DIP_Link" for digit in DIGITS]
    robot = set(names)
    touch = np.zeros(len(held), bool)
    for step, a, b, kind, force, depth in contacts:
        require(
            1 <= step <= len(held) and np.isfinite([force, depth]).all() and force >= 0,
            "Invalid contact",
        )
        pair = (a, b, kind)
        pairs[pair] = max(pairs[pair], depth)
        for body, other in ((a, b), (b, a)):
            if body not in BODIES:
                continue
            if other == "desk":
                desk[step - 1, BODIES.index(body)] += force
            elif body in BODIES[1:]:
                require(other not in robot, "Robot touched " + body)
                require(other != "l_piece", "L hit " + body)
            elif other in robot:
                require(other in pads, "Only right fingertips may touch the L")
                touch[step - 1] = True
                if kind == "soft":
                    reports[step - 1, pads.index(other)] += force

    elbow = links[:, [names.index("Link4_L"), names.index("Link4_R")], 2].max()
    safety = verify_motion(elbow, pairs, robot)
    palm = links[:, names.index("right_hand_base_link"), 3:]
    verify_hand_posture(palm, "right", min_down=0.2)
    posture = verify_hand_posture(
        palm,
        "right",
        held,
        min_down=0.8,
        tool_axes=-(rot[:, 0, :, 0] @ BASIS.T),
        min_web_cos=0.9,
    )
    active = reports[held] > 0.005
    require(active[:, 0].all() and np.all(active.sum(1) >= 3), "Lost opposing grasp")
    require(not desk[held, 0].any(), "L touched desk during carry")
    require(not touch[-HZ // 2 :].any(), "Hand did not release")
    require(np.all(desk[-HZ // 2 :].mean(0) > 0.1), "Missing final support")
    return {
        "safety": safety,
        "posture": posture,
        "min_pad_count": int(active.sum(1).min()),
        "min_pad_load_N": reports[held].min(0).tolist(),
    }


@lru_cache
def reporting_names():
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    return frozenset(
        p.GetName()
        for p in stage.GetPrimAtPath("/revotron_bimanual").GetChildren()
        if p.GetAttribute("physxContactReport:threshold").Get() == 0
    )


def verify(*, poses, links, names, contacts, masses, materials, plan_ticks, steps):
    poses, links = np.asarray(poses, float), np.asarray(links, float)
    require(
        steps == plan_ticks * SUBSTEPS
        and steps > HZ
        and len(names) == 66
        and set(names) == reporting_names(),
        "Incomplete 480 Hz evidence",
    )
    for arr, count in ((poses, 3), (links, 66)):
        require(
            arr.shape == (steps, count, 7)
            and np.isfinite(arr).all()
            and np.allclose(np.linalg.norm(arr[:, :, 3:], axis=2), 1, atol=1e-5),
            "Invalid body or link poses",
        )
    require(np.allclose(masses, MASSES), "Unexpected masses")
    for name, mats in zip(BODIES, materials, strict=True):
        expected = [[0.32, 0.28, 0]]
        if name == "l_piece":
            expected.append([0.95, 0.85, 0])
        actual = np.unique(mats, axis=0)
        require(
            actual.shape == (len(expected), 3) and np.allclose(actual, expected),
            "Unexpected friction or restitution",
        )
    pos = (poses[:, :, :3] - ORIGIN) @ BASIS * 1000
    rot = BASIS.T @ Rotation.from_quat(poses[:, :, 3:].reshape(-1, 4)).as_matrix().reshape(
        steps, 3, 3, 3
    )
    ends, obstacle = opening(pos, rot)
    held, transit = passage(pos, rot, ends)
    return {**obstacle, **transit, **check_contacts(contacts, names, links, held, rot)}


def verify_mt(samples, regions, result, ticks):
    """Check the live, unscaled RevoSim MT observations, once per 60 Hz command."""
    require(
        len(samples) == ticks
        and all(
            s["tick"] == i and s["step"] == i * SUBSTEPS and 0 <= s["matrix_error"] < 2e-6
            for i, s in enumerate(samples, 1)
        ),
        "Viewer and MT out of sync",
    )
    require(
        all(s["right"]["targets"] == ["/World/Objects/l_piece"] for s in samples),
        "Wrong tactile target",
    )
    depth = np.array([s["right"]["depth_mm"] for s in samples])
    channels = np.array([s["right"]["pressure"] for s in samples])
    labels = np.asarray(regions["right"])
    require(
        depth.shape == (ticks, 5)
        and channels.shape == (ticks, 451)
        and labels.shape == (451,)
        and np.isfinite(depth).all()
        and np.isfinite(channels).all(),
        "Invalid MT data",
    )
    tip = []
    for finger in DIGITS:
        mask = labels == finger + "_tip"
        require(mask.any(), "Missing pressure region")
        tip.append(channels[:, mask].max(1))
    pressure = np.column_stack(tip)
    start, end = result["lift_steps"]
    # Include steady grasp and lowering, even before lift-off and after touchdown.
    selected = [s["tick"] for s in samples if s["action"] in ("Hold", "Rest")]
    require(
        selected and selected[0] * SUBSTEPS <= start < end <= selected[-1] * SUBSTEPS,
        "Missing hold before lift or after placement",
    )
    held = slice(selected[0] - 1, selected[-1])
    live = (depth[held] > 0.15) & (pressure[held] > 0)
    require(live[:, 0].all() and (live.sum(1) >= 3).all(), "Lost multi-finger MT")
    require(not depth[-1].any() and not pressure[-1].any(), "MT still active at rest")
    return {
        "grip_ticks": [selected[0], selected[-1]],
        "min_digits": int(live.sum(1).min()),
        "min_depth_mm": depth[held].min(0).tolist(),
        "peak_depth_mm": depth.max(0).tolist(),
        "min_tip_pressure": pressure[held].min(0).tolist(),
        "max_stage_matrix_error": max(s["matrix_error"] for s in samples),
    }
