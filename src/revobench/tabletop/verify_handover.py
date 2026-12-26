"""Replay utensil transfer from contact impulses and measured world transforms."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .safety import RIGID_MM, require, verify_hand_posture, verify_motion

TASK = "proposal_76_utensil_safe_handover"
MODELS = Path(__file__).parents[1] / "models"
ORIGIN = np.array([0, 0, 0.8225])
BODIES = ("knife", "tray")
MASSES = (0.061, 0.48)
MATERIALS = {"Steel": (0.30, 0.25), "Rosewood": (0.95, 0.85), "Tray": (0.72, 0.60)}
TRAY_SIZE = (364, 275, 42)
TRAY_XY = (-158, 483)
START = (140, 396, -10)
SIDES = ("left", "right")
DIGITS = ("thumb", "index", "middle", "ring", "little")
RATE = 480
PHASES = (
    (31, "Settle"),
    (155, "Reach for handle"),
    (205, "Lower right hand"),
    (259, "Close on handle"),
    (313, "Lift knife"),
    (384, "Offer handle"),
    (431, "Align left hand"),
    (467, "Take hold"),
    (500, "Share load"),
    (536, "Release right hand"),
    (557, "Clear blade"),
    (663, "Carry to tray"),
    (730, "Set down"),
    (777, "Open left hand"),
    (837, "Clear tray"),
    (942, "Withdraw"),
    (1070, "Rest in tray"),
)


@lru_cache
def expected_links():
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    return frozenset(
        prim.GetName()
        for prim in stage.GetPrimAtPath("/revotron_bimanual").GetChildren()
        if prim.GetAttribute("physxContactReport:threshold").Get() == 0
    )


@lru_cache
def geometry():
    """Read the displayed solids and the inner limits of the four rising walls."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / (TASK + ".usdc")))
    root = stage.GetPrimAtPath("/World/Objects")
    return tuple(
        {
            mesh.GetName(): np.array(mesh.GetAttribute("points").Get(), float) * 1000
            for mesh in root.GetChild(name).GetChildren()
        }
        for name in BODIES
    )


def array(value, shape, key):
    a = np.asarray(value, float)
    require(a.shape == shape and np.isfinite(a).all(), "Missing or invalid " + key)
    return a


def transforms(values):
    require(
        np.allclose(np.linalg.norm(values[..., 3:], axis=-1), 1, atol=1e-5), "Invalid quaternion"
    )
    pos = (values[..., :3] - ORIGIN) * 1000
    rot = Rotation.from_quat(values[..., 3:].reshape(-1, 4)).as_matrix()
    return pos, rot.reshape(*values.shape[:-1], 3, 3)


def history(pairs, contacts, names, states, pos, rot):
    """Index every contact by measured substep, retaining the collider and sign."""
    links = frozenset(names)
    n = len(pos)
    knife, tray = geometry()
    fingers = {
        f"{side}_{digit}_DIP_Link": (i, j)
        for i, side in enumerate(SIDES)
        for j, digit in enumerate(DIGITS)
    }
    forces = np.zeros((n, 2, 5))
    support = np.zeros((n, 3))  # desk on knife, tray on knife, desk on tray
    touching = np.zeros((n, 2), bool)
    support_contact = np.zeros((n, 2), bool)
    depths = {}
    handle_x = []
    c = np.asarray(contacts, float)
    require(
        c.ndim == 2 and c.shape[1] == 13 and len(c) and np.isfinite(c).all(),
        "Invalid contact array",
    )
    measured = np.einsum("ij,ij->i", c[:, 4:7], c[:, 10:13]) * RATE
    require(
        np.allclose(measured, c[:, 2], rtol=1e-6, atol=1e-8),
        "Normal load inconsistent with impulse",
    )
    step, pair = c[:, :2].astype(int).T
    require(
        (step == c[:, 0]).all()
        and (pair == c[:, 1]).all()
        and step.min() >= 1
        and step.max() <= n
        and pair.min() >= 0
        and pair.max() < len(pairs)
        and (c[:, 2] >= 0).all()
        and np.allclose(np.linalg.norm(c[:, 4:7], axis=1), 1, atol=1e-4),
        "Invalid contact report",
    )
    for index, (a, b, kind, ca, cb) in enumerate(pairs):
        rows = c[pair == index]
        require(a != b and {a, b} <= links | {"knife", "tray", "desk"}, "Unexpected actors")
        require(
            kind == "rigid" or (kind == "soft" and (a in fingers or b in fingers)),
            "Unknown contact material",
        )
        if b in links or a == "desk" or (a == "tray" and b == "knife"):
            a, b, ca, cb = b, a, cb, ca
            rows[:, 4:7] *= -1
        if a in links and b == "knife":
            # Even a proximity report on the blade is disallowed. A second
            # check in local coordinates catches a mislabeled contact shape.
            require(cb in knife and cb != "blade", "Robot touched the blade or point")
        rows = rows[(rows[:, 2] > 0) | (rows[:, 3] > 0)]
        if not len(rows):
            continue
        key = (a, b, kind)
        depths[key] = max(depths.get(key, 0.0), float(rows[:, 3].max()))
        ids = rows[:, 0].astype(int) - 1
        if a in links:
            if b in links or b == "desk":
                continue  # Audited by verify_motion.
            require(b == "knife" and a in fingers, "Unexpected robot contact")
            local = np.einsum("ij,ijk->ik", (rows[:, 7:10] - pos[ids, 0]) * 1000, rot[ids, 0])
            lo, hi = knife[cb].min(0), knife[cb].max(0)
            require(
                ((local >= lo - 1) & (local <= hi + 1)).all()
                and (local[:, 0] < knife["blade"][:, 0].min()).all(),
                "Outside handle",
            )
            handle_x.extend(local[:, 0])
            i, j = fingers[a]
            distance = np.linalg.norm(rows[:, 7:10] - states[ids, names.index(a), :3], axis=1)
            require((distance < 0.04).all(), "Contact away from fingertip")
            lateral = np.einsum("ij,ij->i", rows[:, 4:7], rot[ids, 0, :, 1])
            side = -1 if j == 0 else 1
            require(
                (side * local[:, 1] > 0).all() and (side * lateral > 0.5).all(),
                "No thumb opposition",
            )
            require(((2 * i - 1) * local[:, 0] > 0).all(), "Wrong end of handle")
            np.add.at(forces[:, i, j], ids, rows[:, 2])
            touching[ids, i] = True
        else:
            require(kind == "rigid", "Invalid support class")
            if a == "knife":
                require(
                    ca in knife and (b == "desk" or (b == "tray" and cb == "floor")),
                    "Knife struck the tray rim",
                )
            else:
                require(a == "tray" and ca in tray and b == "desk", "Invalid tray support")
            k = {("knife", "desk"): 0, ("knife", "tray"): 1, ("tray", "desk"): 2}[a, b]
            if a == "knife":
                support_contact[ids, k] = True
            np.add.at(support[:, k], ids, rows[:, 2] * rows[:, 6])
    require(len(handle_x), "No handle contacts")
    return (
        forces,
        support,
        support_contact,
        touching,
        depths,
        [float(min(handle_x)), float(max(handle_x))],
    )


def check_transfer(forces, support, support_contact, touching, knife_pos, knife_rot, low):
    """Recover takeoff, handover and landing from forces, independent of the plan."""
    desk, tray, _ = support.T
    require((desk[32:160] > 0).all() and not touching[:160].any(), "Missing initial rest")
    require((tray > 0).any(), "No tray support")
    up = np.flatnonzero(desk > 0)[-1] + 1
    down = np.flatnonzero(tray > 0)[0]
    # Compressive support and overlap are independent. In particular the last
    # overlap can outlast the unloading impulse at lift-off.
    last_desk = np.flatnonzero(support_contact[:, 0])[-1]
    require(
        up < down and not support_contact[:up, 1].any() and low[: last_desk + 1].max() < 1,
        "Return to desk or premature tray contact",
    )
    air = np.arange(up, down)
    gripping = (forces > 0.05).sum(2) >= 3
    gripping &= forces[:, :, 0] > 0.05
    require(gripping[air].any(1).all(), "Unsupported knife during transfer")

    def sustained(mask):
        # A single impact at closure or release is not sustained opposition.
        ids = np.flatnonzero(mask)
        runs = np.split(ids, 1 + np.flatnonzero(np.diff(ids) > 1))
        holds = [run for run in runs if len(run) >= RATE // 10]
        require(len(holds) == 1, "Missing or interrupted loaded grasp")
        return holds[0]

    left, right = map(sustained, gripping.T)
    begin, end = left[0], right[-1]
    ltouch, rtouch = [np.flatnonzero(v) for v in touching.T]
    require(
        right[0] < up < ltouch[0] <= begin < end <= rtouch[-1] < down <= left[-1],
        "Wrong handover order",
    )
    require(not support_contact[: rtouch[-1] + 1, 1].any(), "Tray touched before transfer")
    require((tray[ltouch[-1] + 1 :] > 0).all(), "Interrupted tray support after release")
    both = slice(begin, end + 1)
    require(
        end - begin >= RATE // 3 and begin - up >= RATE // 3 and down - end >= RATE // 3,
        "No sustained solo and shared carries",
    )
    require(
        low[both].min() > 40 and low[air].min() >= -RIGID_MM,
        "Knife below workspace or handover too low",
    )
    require((low[ltouch[0] : rtouch[-1] + 1] > 30).all(), "Handover near a support")
    require(np.ptp(knife_pos[both, 2]) < 8, "Drop during shared grasp")
    require((np.abs(knife_rot[air, 2, 0]) < np.sin(np.deg2rad(15))).all(), "Blade pitched too far")
    axis = knife_rot[:, :, 0]
    butt = knife_pos - 83 * axis
    turn = np.rad2deg(np.arccos(np.clip(axis[up] @ axis[begin], -1, 1)))
    require(turn > 5 and butt[up, 0] - butt[begin, 0] > 60, "Missing handle-first offer")
    require(knife_pos[end, 0] - knife_pos[down, 0] > 80, "No receiver carry")
    return {
        "takeoff_step": int(up + 1),
        "landing_step": int(down + 1),
        "offer_rotation_deg": float(turn),
        "handle_travel_mm": float(butt[up, 0] - butt[begin, 0]),
        "grip_steps": {
            "left": [int(begin + 1), int(left[-1] + 1)],
            "right": [int(right[0] + 1), int(end + 1)],
        },
        "overlap_s": float((end - begin) / RATE),
        "overlap_min_load_N": forces[both].sum(2).min(0).tolist(),
        "overlap_min_clearance_mm": float(low[both].min()),
        "giver_last_contact_step": int(rtouch[-1] + 1),
        "receiver_last_contact_step": int(ltouch[-1] + 1),
    }


REST = 2 * RATE + 1


def check_rest(pos, rot, support, touching, joints, home):
    """Test the entire knife in the moving basin, including both end caps."""
    require(len(pos) >= REST and not touching[-REST:].any(), "Hands still in contact")
    require(np.max(np.abs(joints[-REST:] - home)) < 0.01, "Arms not withdrawn")
    floor_load = support[-REST:, 1]
    require(
        (floor_load > 0).all() and (support[-REST:, 2] > 0).all() and not support[-REST:, 0].any(),
        "Interrupted tray support",
    )
    require(np.isclose(floor_load.mean(), MASSES[0] * 9.81, rtol=0.05), "Missing weight on tray")
    knife, tray = geometry()
    vertices = np.vstack(list(knife.values()))
    p, r = pos[-REST:], rot[-REST:]
    world = p[:, 0, None, :] + vertices @ r[:, 0].transpose(0, 2, 1)
    local = (world - p[:, 1, None, :]) @ r[:, 1]
    limits = np.array(
        [
            tray["far"][:, 0].max(),
            tray["entry"][:, 0].min(),
            tray["south"][:, 1].max(),
            tray["north"][:, 1].min(),
        ]
    )
    x, y, z = np.moveaxis(local, 2, 0)
    margin = min(x.min() - limits[0], limits[1] - x.max(), y.min() - limits[2], limits[3] - y.max())
    require(margin > 0, "Knife outside basin")
    require(
        z.max() < min(tray[k][:, 2].max() for k in ("far", "entry", "north", "south"))
        and (abs(z.min(axis=1) - tray["floor"][:, 2].max()) < RIGID_MM).all(),
        "Not seated in recess",
    )
    tip_xy = local[:, np.argmax(vertices[:, 0]), :2]
    heel_xy = local[:, np.argmin(vertices[:, 0]), :2]
    axis = (r[:, 1].transpose(0, 2, 1) @ r[:, 0])[:, :, 0]
    require(
        (axis[:, 0] > 0.8).all()
        and (heel_xy[:, 0] < 0).all()
        and (tip_xy[:, 0] > 0).all()
        and (np.sum(-heel_xy * axis[:, :2], axis=1) > 0).all(),
        "Tip not directed into the tray",
    )
    # A bounding-box diagonal bounds any two samples, not just the start
    # and end. Apply it to each vertex, so spin also counts toward drift.
    drift = np.linalg.norm(np.ptp(world, axis=0), axis=1).max()
    relative = np.linalg.norm(np.ptp(local, axis=0), axis=1).max()
    require(max(drift, relative) < 0.5, "Knife drift exceeds 0.5 mm")
    return {
        "settle_s": (REST - 1) / RATE,
        "knife_drift_mm": float(drift),
        "tray_relative_drift_mm": float(relative),
        "inside_margin_mm": float(margin),
        "tip_xy_in_tray_mm": tip_xy[-1].tolist(),
        "tray_min_N": float(floor_load.min()),
        "tray_mean_N": float(floor_load.mean()),
    }


def verify(trace):
    """The live skill and the offline replay use this exact acceptance gate."""
    ticks = PHASES[-1][0]
    n = 8 * ticks
    require(
        trace["task"] == TASK
        and trace["rate_hz"] == RATE
        and tuple(trace["body_order"]) == BODIES
        and trace["ticks"] == trace["plan_ticks"] == ticks
        and np.array_equal(trace["steps"], np.arange(1, n + 1)),
        "Incomplete physics trace",
    )
    names = list(trace["robot_links"])
    links = frozenset(names)
    require(len(names) == len(links) == 66 and links == expected_links(), "Incomplete RevoTron")
    require(
        np.allclose(array(trace["masses_kg"], (2,), "mass"), MASSES, atol=1e-6, rtol=0)
        and np.allclose(
            array(trace["materials"], (3, 3), "materials"),
            [(*m, 0) for m in MATERIALS.values()],
            atol=1e-6,
            rtol=0,
        ),
        "Wrong object properties",
    )
    states = array(trace["link_poses_m_xyzw"], (n, 66, 7), "link transforms")
    require(
        np.allclose(np.linalg.norm(states[:, :, 3:], axis=2), 1, atol=1e-5), "Invalid link rotation"
    )
    elbows = states[:, [names.index("Link4_" + s) for s in "LR"], 2]
    palms = states[:, [names.index(side + "_hand_base_link") for side in SIDES]]
    q = array(trace["joints_rad"], (n, 2, 28), "robot joints")
    home = array(trace["home_rad"], (2, 28), "home pose")
    require(np.allclose(q[0], home, atol=0.01), "Unexpected initial posture")
    bodies = array(trace["poses_m_xyzw"], (n, 2, 7), "body transforms")
    pos, rot = transforms(bodies)
    require(np.allclose(pos[0, :, :2], [START[:2], TRAY_XY], atol=1), "Unexpected initial layout")
    require(
        np.linalg.norm(np.diff(pos, axis=0), axis=2).max() < 2
        and np.linalg.norm(np.diff(rot, axis=0), axis=(2, 3)).max() < 0.1,
        "Discontinuous motion",
    )
    forces, support, support_contact, touching, depths, span = history(
        trace["pairs"], trace["contacts"], names, states, bodies[:, :, :3], rot
    )
    safety = verify_motion(elbows.max(), depths, links)
    posture = {}
    for i, side in enumerate(SIDES):
        hand = palms[:, i, 3:]
        posture[side] = verify_hand_posture(hand, side, min_down=0.25)
        # The two thumb webs face each other along the offered handle.
        posture[side]["working"] = verify_hand_posture(
            hand,
            side,
            touching[:, i],
            min_down=0.65,
            tool_axes=(1 - 2 * i) * rot[:, 0, :, 0],
            min_web_cos=0.7,
            max_pitch_deg=15,
        )
    vertices = np.vstack(list(geometry()[0].values()))
    low = pos[:, 0, 2] + (rot[:, 0, 2] @ vertices.T).min(1)
    require(low.min() >= -RIGID_MM, "Knife below desk")
    transfer = check_transfer(forces, support, support_contact, touching, pos[:, 0], rot[:, 0], low)
    rest = check_rest(pos, rot, support, touching, q, home)
    return {
        "steps": n,
        "blade_contacts": 0,
        "handle_x_mm": span,
        "safety": safety,
        "posture": posture,
        **transfer,
        **rest,
    }


def verify_mt(samples, regions, result, ticks):
    """Gate both real tip maps at each measured grip, including simultaneous hold."""
    require(
        len(samples) == ticks
        and ticks > 0
        and ticks * 8 == result["steps"]
        and all(
            row["tick"] == i and row["step"] == i * 8 and 0 <= row["matrix_error"] < 2e-6
            for i, row in enumerate(samples, 1)
        ),
        "MT and Viewer out of sync",
    )
    report = {"max_matrix_error": max(row["matrix_error"] for row in samples)}
    steps = 8 * np.arange(1, ticks + 1)
    both = np.ones(ticks, bool)
    for side in SIDES:
        require(
            all(row[side]["targets"] == ["/World/Objects/knife"] for row in samples),
            "MT tracking the wrong body",
        )
        depth = array([row[side]["depth_mm"] for row in samples], (ticks, 5), "MT depths")
        channels = array([row[side]["pressure"] for row in samples], (ticks, 451), "MT pressure")
        labels = np.asarray(regions[side])
        require(
            (depth >= 0).all() and (channels >= 0).all() and labels.shape == (451,), "Invalid MT"
        )
        pressure = []
        for digit in DIGITS:
            mask = labels == digit + "_tip"
            require(mask.any(), "Missing fingertip taxels")
            pressure.append(channels[:, mask].max(1))
        pressure = np.column_stack(pressure)
        first, last = result["grip_steps"][side]
        grip = (first <= steps) & (steps <= last)
        both &= grip
        active = (depth > 0.15) & (pressure > 0)
        require(grip.any() and (active[grip].sum(1) >= 3).all(), "Lost three-finger MT on " + side)
        require(not depth[-1].any() and not channels[-1].any(), "MT active after release")
        report[side] = {
            "grip_ticks": (np.flatnonzero(grip)[[0, -1]] + 1).tolist(),
            "min_active": int(active[grip].sum(1).min()),
            "weakest_third_mm": float(
                np.sort(np.where(active, depth, 0)[grip], axis=1)[:, -3].min()
            ),
            "peak_depth_mm": depth.max(0).tolist(),
            "peak_pressure": pressure.max(0).tolist(),
        }
    require(both.any(), "Missing simultaneous MT")
    report["overlap_frames"] = int(both.sum())
    return report
