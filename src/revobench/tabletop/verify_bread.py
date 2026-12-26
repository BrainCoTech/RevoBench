"""Replay the bread turn from every 480 Hz PhysX contact report.

Poses use millimetres relative to the tabletop origin and xyzw quaternions.
Each contact contains two actors, compliance class, normal load in N,
penetration in mm, world point in mm and unit normal towards the first actor.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection
from scipy.spatial.transform import Rotation

from .safety import RIGID_MM, require, verify_motion

TASK = "proposal_07_turn_bread"
BODIES = ("plate", "bread", "fork", "spatula")
MASSES = dict(zip(BODIES, (0.360, 0.047, 0.050, 0.072), strict=True))
HANDS = {"fork": "left", "spatula": "right"}
RATE = 480
SETTLE = RATE // 2
GRAVITY_STEPS = RATE // 2
PICKUP_STEPS = RATE // 4
MIN_LOAD = 0.005
MODELS = Path(__file__).parents[1] / "models"


@lru_cache
def expected_links():
    """Recover the original Public reporting set even when replaying outside Kit."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    links = stage.GetPrimAtPath("/revotron_bimanual").GetChildren()
    return frozenset(
        p.GetName()
        for p in links
        if p.GetAttribute("physxContactReport:threshold").Get() == 0.0
    )


@lru_cache
def geometry():
    """Derive the slice normal, rim and handle coordinate frames from the visual meshes."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / (TASK + ".usdc")))
    meshes = {}
    for body in BODIES:
        mesh = stage.GetPrimAtPath(f"/World/Objects/{body}/mesh")
        vertices = np.array(mesh.GetAttribute("points").Get(), dtype=float) * 1000
        faces = np.array(mesh.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3)
        meshes[body] = (vertices, faces)
    bread = meshes["bread"][0]
    _, axes = np.linalg.eigh(np.cov(bread.T))
    normal = axes[:, 0] * np.sign(axes[2, 0])
    level, _ = Rotation.align_vectors([0, 0, 1], normal)
    flat = level.apply(bread)
    center = level.inv().apply((flat.min(0) + flat.max(0)) / 2)
    rim = ConvexHull(meshes["plate"][0][:, :2]).equations
    # Use the inscribed circle of the polygonal lip.
    radius = min(-rim[:, 2])
    return meshes, normal, center, radius, bread[ConvexHull(bread).vertices]


def measure(poses, reference=0):
    """Measure the true face, independent of yaw and translation."""
    p = np.asarray(poses, dtype=float)
    require(
        p.ndim == 3 and p.shape[1:] == (4, 7) and np.isfinite(p).all(),
        "Invalid body poses",
    )
    require(
        np.allclose(np.linalg.norm(p[:, :, 3:], axis=-1), 1, atol=1e-5),
        "Invalid rotation",
    )
    r = Rotation.from_quat(p[:, :, 3:].reshape(-1, 4)).as_matrix().reshape(-1, 4, 3, 3)
    pos = p[:, :, :3]
    _, axis, center, _, _ = geometry()
    normals = r[:, 1] @ axis
    centers = pos[:, 1] + r[:, 1] @ center
    angle = np.degrees(np.arccos(np.clip(normals @ normals[reference], -1, 1)))
    return pos, r, centers, normals, angle


def inside_plate(pos, r):
    """Project the entire convex envelope of the bread into the moving plate frame."""
    _, _, _, radius, vertices = geometry()
    m = r[:, 0].transpose(0, 2, 1)
    offset = (m @ (pos[:, 1] - pos[:, 0])[:, :, None]).transpose(0, 2, 1)
    pts = vertices @ (m @ r[:, 1]).transpose(0, 2, 1) + offset
    return (np.linalg.norm(pts[:, :, :2], axis=-1).max(1) <= radius) & (
        pts[:, :, 2].mean(1) > 0
    )


@lru_cache
def tool_vertices(name):
    """A linear height reaches its minimum at an extreme vertex of the tool."""
    vertices = geometry()[0][name][0]
    return vertices[ConvexHull(vertices).vertices]


@lru_cache
def working_normal(name):
    """The upper face of both tools points along local +Z."""
    require(name in HANDS, "Invalid tool")
    return np.array([0.0, 0.0, 1.0])


def pickup(pos, rot, reports, grips, until):
    """Both whole tools must leave the desk in opposing grips before food contact.

    Check the lowest vertex, including the tines and blade. A raised handle,
    a contact force on the fingers or a momentary bounce cannot establish a lift.
    """
    heights = np.column_stack(
        [
            pos[:until, j, 2] + (rot[:until, j, 2] @ tool_vertices(name).T).min(axis=1)
            for j, name in enumerate(HANDS, 2)
        ]
    )
    clear = np.array(
        [
            not any(
                (a == "desk" and b in HANDS) or (b == "desk" and a in HANDS)
                for a, b, *_ in row
            )
            for row in reports[:until]
        ],
        dtype=bool,
    )
    flying = (heights > RIGID_MM).all(axis=1) & clear
    held = (grips[:until] > MIN_LOAD).all(axis=2)
    up = np.column_stack(
        [rot[:until, j, 2] @ working_normal(name) for j, name in enumerate(HANDS, 2)]
    )
    carried = flying & held.all(axis=1) & (up > 0).all(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[False, carried, False]))
    starts, stops = edges[::2], edges[1::2]
    require(
        len(starts) and (stops - starts).max() >= PICKUP_STEPS,
        "No sustained dual pickup",
    )
    start = starts[np.argmax(stops - starts)]
    require(clear[start:].all(), "Tool returned to desk during transfer")
    require(
        np.all(grips[start:until] > MIN_LOAD),
        "Lost opposing handle grip during transfer",
    )
    turns = {}
    for i, name in enumerate(HANDS):
        face = up[:, i]
        require(np.all(face > 0), f"Inverted {name} before food contact")
        support = [
            any({a, b} == {"desk", name} and f > MIN_LOAD for a, b, _, f, *_ in row)
            for row in reports[:SETTLE]
        ]
        require(all(support), f"Missing initial desk support for {name}")
        turns[name] = {
            "initial_working_normal_z": float(face[0]),
            "minimum_working_normal_z_in_transfer": float(face[start:].min()),
            "working_normal_z_at_approach": float(face[-1]),
        }
    return {
        "tool_orientation": turns,
        "dual_pickup_s": float((stops - starts).max() / RATE),
        "peak_shared_clearance_mm": float(heights[carried].min(axis=1).max()),
        "peak_whole_tool_clearance_mm": dict(
            zip(HANDS, heights[carried].max(axis=0).tolist(), strict=True)
        ),
    }


def check_initialization(rows, links):
    """Audit passive gravity settling separately from the supported manipulation.

    The initial placements have a small air gap at reset. Neither
    hand operates the tools during initialization. All contacts in this
    fixed window remain part of the safety and geometry audit.
    """
    poses = [row["poses"] for row in rows]
    reports = [row["contacts"] for row in rows]
    pos, rot, centers, normals, angle = measure(poses, reference=-1)
    loads, vertical, _, _, engaged, _, _ = contacts(
        reports, links, pos, rot, centers, normals
    )
    require(len(rows) == GRAVITY_STEPS, "Wrong initialization duration")
    require(
        not engaged.any() and not loads[:, 1:].any(), "Contact during initialization"
    )
    require(inside_plate(pos, rot).all(), "Bread left plate during initialization")
    require(np.all(normals[:, 2] > np.cos(np.deg2rad(15))), "Wrong initial face")
    steady = slice(GRAVITY_STEPS // 2, None)
    require(np.all(vertical[steady, 0] > 0), "Unsettled plate support")
    require(np.all(angle[steady] < 3), "Unsettled initial orientation")
    check_surfaces(pos, rot)
    return {
        "settling_steps": len(rows),
        "settling_unloaded_steps": int((vertical[:, 0] <= 0).sum()),
    }


def check_surfaces(pos, r):
    """Check tool triangles and tine endpoints against the convex toast interior.

    Offset each unit supporting plane by the public rigid contact allowance.
    This is an audit only. Neither the visual mesh nor the collider is inset.
    """
    import fcl

    meshes, _, _, _, _ = geometry()
    objects = {}
    for name in ("bread", "fork", "spatula"):
        vertices, faces = meshes[name]
        if name == "bread":
            planes = ConvexHull(vertices).equations.copy()
            planes[:, 3] += RIGID_MM
            vertices = HalfspaceIntersection(planes, vertices.mean(0)).intersections
            faces = ConvexHull(vertices).simplices
        model = fcl.BVHModel()
        model.beginModel(len(faces), len(vertices))
        model.addSubModel(vertices, faces)
        model.endModel()
        objects[name] = fcl.CollisionObject(model)
    request = fcl.CollisionRequest()
    relative = r[:, 1].transpose(0, 2, 1)
    for j, tool in enumerate(("fork", "spatula"), 2):
        t = (relative @ (pos[:, j] - pos[:, 1])[:, :, None])[:, :, 0]
        rr = relative @ r[:, j]
        # Broad phase only. The intersection test uses the actual triangle meshes.
        extent = np.linalg.norm(meshes[tool][0], axis=1).max()
        bound = np.linalg.norm(meshes["bread"][0], axis=1).max() + extent
        for k in np.flatnonzero(np.linalg.norm(t, axis=1) <= bound):
            if tool == "fork":
                points = meshes[tool][0]
                tips = points[points[:, 0] == points[:, 0].max()] @ rr[k].T + t[k]
                require(
                    np.all((tips @ planes[:, :3].T + planes[:, 3]).max(axis=1) >= 0),
                    f"fork intersects bread interior at tine tips at substep {k + 1}",
                )
            objects[tool].setTransform(fcl.Transform(rr[k], t[k]))
            require(
                not fcl.collide(
                    objects["bread"], objects[tool], request, fcl.CollisionResult()
                ),
                f"{tool} intersects the bread mesh at substep {k + 1}",
            )


def contacts(rows, links, pos, rot, centers, normals):
    """Resolve contact points in each free body's measured frame, including both handle ends."""
    count = len(rows)
    supports = np.zeros((count, 3))  # plate, fork, spatula
    vertical = np.zeros_like(supports)
    grips = np.zeros((count, 2, 2))  # tool, thumb versus other fingers
    pads = np.zeros((count, 2, 5))
    engaged = np.zeros((count, 2), bool)
    under = np.zeros(count, bool)
    side = np.zeros(count, bool)
    known = set(links) | set(BODIES) | {"desk"}
    for i, row in enumerate(rows):
        for a, b, kind, f, depth, *values in row:
            require(a in known and b in known and a != b, "Unknown contact pair")
            require(
                len(values) == 6
                and np.isfinite([f, depth, *values]).all()
                and kind in ("rigid", "soft")
                and f >= 0,
                "Invalid contact or tensile force",
            )
            point = np.asarray(values[:3])
            n = np.asarray(values[3:])
            require(abs(np.linalg.norm(n) - 1) < 1e-4, "Invalid contact normal")
            if b in links or b == "bread":
                a, b, n = b, a, -n
            if a == "bread" or b == "bread":
                require(a not in links and b not in links, "Robot touched bread")
                require(b in ("plate", "fork", "spatula"), "Bread touched non-support")
                j = ("plate", "fork", "spatula").index(b)
                supports[i, j] += f
                vertical[i, j] += f * n[2]
                if j:
                    require(
                        kind == "rigid" and depth <= RIGID_MM,
                        "Invalid tool penetration",
                    )
                    local = rot[i, j + 1].T @ (point - pos[i, j + 1])
                    v = point - centers[i]
                    face = v @ normals[i]
                    if b == "fork":
                        require(local[0] >= 105, "Fork handle contacted bread")
                        side[i] |= (
                            f > MIN_LOAD and np.linalg.norm(v - face * normals[i]) >= 40
                        )
                    else:
                        require(local[0] >= 92, "Spatula handle contacted bread")
                        under[i] |= f > MIN_LOAD and face < 0 and n @ normals[i] > 0
            elif a in links and b in BODIES:
                require(b in HANDS, "Robot pushed plate")
                require(
                    a.startswith(HANDS[b] + "_")
                    and a.split("_")[1]
                    in ("thumb", "index", "middle", "ring", "little"),
                    "Wrong hand or arm on tool",
                )
                j = int(b == "spatula")
                x = (rot[i, j + 2].T @ (point - pos[i, j + 2]))[0]
                require(-70 <= x <= 66, "Tool grasp outside handle")
                digit = int("_thumb_" not in a)
                grips[i, j, digit] += f
                if kind == "soft":
                    pads[
                        i,
                        j,
                        ("thumb", "index", "middle", "ring", "little").index(
                            a.split("_")[1]
                        ),
                    ] += f
                engaged[i, j] = True
    return supports, vertical, grips, pads, engaged, under, side


def hand_posture(hand_xyzw, rot, engaged, active):
    """Audit measured hand frames, not the commanded wrist or the tool roll.

    In the RevoTron hand base, +X points through the palm pad. The vector
    from the little finger to the index is -Y on the left and +Y on the
    right. Both working ends point along local +X.
    """
    q = np.asarray(hand_xyzw, dtype=float)
    require(
        q.shape == (len(rot), 2, 4)
        and np.isfinite(q).all()
        and np.allclose(np.linalg.norm(q, axis=2), 1, atol=1e-5),
        "Missing or invalid hand orientations",
    )
    bases = Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(len(rot), 2, 3, 3)
    signs = np.array([-1.0, 1.0])
    palms = bases[..., 0]
    web = bases[..., 1] * signs[None, :, None]
    heads = rot[:, 2:, :, 0]
    toward = (web * heads).sum(2)
    down = -palms[..., 2]
    inward = -signs * palms[..., 0]
    require(np.all(down[engaged] >= 0), "Palm up while handling a tool")
    require(np.all(toward[engaged] > 0), "Thumb web points away from working end")
    require(
        ((down[engaged] >= 0.25) | (inward[engaged] >= 0.7)).all(),
        "Grip neither overhand nor inward during handling",
    )
    require(
        np.all(np.abs(heads[..., 2][engaged]) < np.cos(np.deg2rad(15))),
        "Vertical tool during handling",
    )
    require(
        np.all(np.abs(heads[:, 1, 2][engaged[:, 1]]) <= np.sin(np.deg2rad(50))),
        "Spatula pitch exceeds 50 degrees",
    )
    metrics = {}
    for j, tool in enumerate(HANDS):
        require(engaged[:, j].any(), f"Missing contact with {tool}")
        metrics[tool] = {
            "maximum_pitch_deg": float(
                np.rad2deg(np.arcsin(np.abs(heads[:, j, 2][engaged[:, j]]).max()))
            ),
            "maximum_palm_z_in_contact": float(-down[engaged[:, j], j].min()),
            "maximum_palm_z_during_turn": float(-down[active, j].min()),
            "minimum_web_to_head_cosine": float(toward[engaged[:, j], j].min()),
        }
    return metrics


def check(poses, reports, links, hand_xyzw):
    """Require real tool transfer, continuous support and a stable released half second."""
    count = len(poses)
    require(
        count == len(reports) and count >= 2 * SETTLE + 8, "Incomplete support history"
    )
    # Measure the turn after the initial gravity settling window.
    pos, r, centers, normals, angle = measure(poses, reference=SETTLE - 1)
    forces, vertical, grip, pads, engaged, under, side = contacts(
        reports, links, pos, r, centers, normals
    )
    require(np.all(normals[:SETTLE, 2] > np.cos(np.deg2rad(15))), "Wrong initial face")
    require(inside_plate(pos[:SETTLE], r[:SETTLE]).all(), "Bread starts off plate")
    require(
        not engaged[:SETTLE].any() and not forces[:SETTLE, 1:].any(), "Loaded start"
    )
    require(np.all(angle[SETTLE // 2 : SETTLE] < 3), "Unstable start")
    require(
        np.all(angle[-SETTLE:] >= 165.0 - 1e-8), "Bread did not turn 180 +/- 15 deg"
    )
    require(np.all(vertical[:SETTLE, 0] > 0), "No initial plate support")
    require(np.all(vertical[SETTLE:].max(1) > 0), "Unsupported bread substep")
    require(
        np.all(inside_plate(pos[-SETTLE:], r[-SETTLE:])), "Bread extends past plate rim"
    )
    require(np.all(vertical[-SETTLE:, 0] > 0), "Lost final plate support")
    require(not np.any(forces[-SETTLE:, 1:] > 0), "Tool still supporting bread")
    require(
        np.max(np.linalg.norm(centers[-SETTLE:] - centers[-1], axis=1)) <= 2,
        "Unstable landing position",
    )
    turns = r[-SETTLE:, 1] @ r[-1, 1].T
    require(
        np.max(Rotation.from_matrix(turns).magnitude()) <= np.deg2rad(3),
        "Unstable landing attitude",
    )
    moving = (np.arange(count) >= SETTLE) & (angle > 15) & (angle < 165 - 1e-8)
    require(
        np.any(moving) and (np.abs(np.diff(angle)) < 10).all(), "Discontinuous turn"
    )
    require(np.any(side & (angle < 90)), "Missing fork edge support")
    require(np.any(under & (angle < 90)), "No spatula under bread")
    tool = forces[:, 1:] > MIN_LOAD
    require(np.any(tool.all(1) & moving), "Missing coordinated support")
    span = np.flatnonzero(tool.any(1) | moving)
    active = slice(span[0], span[-1] + 1)
    lift = pickup(pos, r, reports, grip, int(span[0]))
    require(np.all(grip[active] > MIN_LOAD), "Lost opposing handle grip")
    require(np.all(pads[active].max(axis=2) > MIN_LOAD), "Missing fingertip pad loads")
    require(
        np.all((pads[active] > MIN_LOAD).sum(axis=2) >= 3),
        "Fewer than three loaded fingertip pads",
    )
    # The plate can bear the whole load as the slice tips over. The check
    # above still requires positive vertical support at *every* substep.
    require(not engaged[-SETTLE:].any(), "Hands did not release tools")
    posture = hand_posture(hand_xyzw, r, engaged, active)
    check_surfaces(pos, r)
    return {
        **lift,
        "hand_posture": posture,
        "plate_alone_during_turn_substeps": int((moving & ~tool.any(1)).sum()),
        "normal_turn_deg": float(angle[-1]),
        "minimum_turn_in_hold_deg": float(angle[-SETTLE:].min()),
        "hold_seconds": SETTLE / RATE,
        "both_tools_substeps": int(tool.all(1).sum()),
        "support_peak_N": dict(
            zip(("plate", "fork", "spatula"), forces.max(0).tolist(), strict=True)
        ),
    }


def verify(data):
    """Shared entry point for live Kit and saved traces."""
    require(
        data["task"] == TASK
        and data["rate_hz"] == RATE
        and tuple(data["body_order"]) == BODIES,
        "Wrong trace schema",
    )
    rows = data["samples"]
    require(
        len(rows) == data["steps"] == 8 * data["ticks"] == 8 * data["plan_ticks"]
        and len(data["frames"]) == data["ticks"]
        and all(row["step"] == k for k, row in enumerate(rows, 1)),
        "Incomplete run",
    )
    links = frozenset(data["robot_links"])
    require(
        len(links) == 66 and links == expected_links(), "Incomplete robot reporting"
    )
    require(
        set(data["masses_kg"]) == set(MASSES)
        and all(
            np.isclose(data["masses_kg"][key], kg, atol=1e-6, rtol=0)
            for key, kg in MASSES.items()
        ),
        "Runtime mass differs from calibration",
    )
    for key in BODIES:
        actual = np.asarray(data["material_properties"][key])
        expected = [[0.95, 0.85, 0]]
        if key in HANDS:
            expected.insert(0, [0.30, 0.25, 0])
        require(
            actual.shape == (len(expected), 3)
            and np.allclose(actual, expected, atol=1e-6, rtol=0),
            "Unexpected material",
        )
    depths = {}
    for row in rows:
        for a, b, kind, load, depth, *_ in row["contacts"]:
            require(np.isfinite(depth) and np.isfinite(load), "Invalid contact report")
            key = (a, b, kind)
            depths[key] = max(0.0, depths.get(key, 0.0), depth)
    elbows = [row["elbow_m"] for row in rows]
    require(np.isfinite(elbows).all() and len(rows) > 0, "Invalid elbow pose")
    safety = verify_motion(max(elbows), depths, links)
    gravity = data.get("gravity_steps", 0)
    require(gravity in (0, GRAVITY_STEPS), "Wrong initialization duration")
    initialization = {}
    if gravity:
        require(
            all(
                frame.get("label") == "Gravity"
                for frame in data["frames"][: gravity // 8]
            ),
            "Missing gravity phase",
        )
        initialization = check_initialization(rows[:gravity], links)
        rows = rows[gravity:]
    require(
        data.get("hand_frames") == ["left_hand_base_link", "right_hand_base_link"]
        and all("hand_xyzw" in row for row in rows),
        "Missing or invalid hand orientations",
    )
    metrics = check(
        [row["poses"] for row in rows],
        [row["contacts"] for row in rows],
        links,
        [row["hand_xyzw"] for row in rows],
    )
    return {**metrics, **initialization, "safety": safety}


def verify_mt(readings, ticks, first_step, last_step):
    """Check raw RevoSim MT summaries sampled after every other 60 Hz tick.

    The optical depth and pressure must occur on the same fingertip. The
    solver's contact impulses are checked separately in check().
    """
    require(
        [row[0] for row in readings] == list(range(0, ticks, 2)), "Missing MT sample"
    )
    active = [
        sample for tick, sample in readings if first_step <= (tick + 1) * 8 <= last_step
    ]
    require(active, "No MT data during manipulation")
    result = {}
    for side in HANDS.values():
        values = np.asarray(
            [
                [sample[side][key] for key in ("depth_mm", "pressure")]
                for sample in active
            ],
            dtype=float,
        )
        require(
            values.shape == (len(active), 2, 5)
            and np.isfinite(values).all()
            and np.all(values >= 0),
            "Invalid MT values",
        )
        digits = (values > 0).all(axis=1).sum(axis=1)
        require(np.all(digits >= 3), f"Fewer than three active MT fingers on {side}")
        result[side] = int(digits.min())
    return result
