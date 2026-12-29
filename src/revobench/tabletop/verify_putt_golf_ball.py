"""Measure a bimanual putt from 480 Hz PhysX poses and contact reports."""

from collections import defaultdict
from functools import lru_cache
from itertools import groupby
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .safety import RIGID_MM, require, verify_hand_posture, verify_motion

TASK = "putt_golf_ball"
MODELS = Path(__file__).parents[1] / "models"
BODIES = ("putter", "golf", "green")
MASSES = (0.265, 0.0455, 32.0)
GRIP = (0.95, 0.85, 0.0)
METAL = (0.28, 0.22, 0.35)
BALL = (0.32, 0.25, 0.0)
TURF = (0.30, 0.23, 0.0)
BACKING = (0.82, 0.68, 0.0)
WOOD = (0.52, 0.39, 0.0)
HZ, SUBSTEPS = 480, 8
SIDES = ("left", "right")
DIGITS = ("thumb", "index", "middle", "ring", "little")
FINGERS = {
    f"{side}_{digit}_DIP_Link": (hand, finger)
    for hand, side in enumerate(SIDES)
    for finger, digit in enumerate(DIGITS)
}

# Millimetres in the playing surface frame. A putt goes from +X towards -X.
HEIGHT = 160.0
ORIGIN = np.array([-0.033, 0.391, HEIGHT / 1000])
START = -26.0
PARK = 34.0
RADIUS = 21.5
CUP_X = -746.0
CUP_R = 54.0
DEPTH = 50.0
X_EXTENT = (-930.0, 330.0)
HALF_WIDTH = 164.0
TRIM = 12.0
SECTORS = 68
FACE_X = -18.0
LIE_DEG = 70.0
ELBOW_M = 1.15
MAX_WRIST_DEG = 38.0
MAX_REACH_DEG = 165.0
MIN_PALM_IN = 0.50
# The rigid body's local +Z runs along the shaft, from sole to butt.
ADDRESS = Rotation.from_euler("x", 90 - LIE_DEG, degrees=True)
GRIP_ENDS = (350.0, 725.0)
GRIP_RADIUS = 14.0
GRIP_FRONT = 12.0
# Divide the grip between the lead thumb and the trailing little finger.
GRIP_SPLIT = 539.0
PALMS = {f"{side}_hand_base_link": hand for hand, side in enumerate(SIDES)}
THUMB_BASES = {f"{side}_thumb_MCP_Link": hand for hand, side in enumerate(SIDES)}
INDEX_LINKS = {
    f"{side}_index_{joint}_Link": hand
    for hand, side in enumerate(SIDES)
    for joint in ("MCP", "PIP")
}


def paddle_section():
    """CCW outline with the sightline and thumb flat facing local +Y."""
    r = GRIP_RADIUS
    corner = 3.0
    a = np.linspace(np.pi, 2 * np.pi, 25)
    back = np.column_stack((r * np.cos(a), GRIP_FRONT - r + r * np.sin(a)))
    a = np.linspace(0, np.pi / 2, 7)
    edge = np.column_stack(
        (r - corner + corner * np.cos(a), GRIP_FRONT - corner + corner * np.sin(a))
    )
    return np.vstack([back, edge, edge[::-1] * [-1, 1]])


def paddle_distance(xy):
    """Largest signed distance to the supporting planes of the convex sleeve."""
    section = paddle_section()
    edge = np.roll(section, -1, axis=0) - section
    normal = edge[:, ::-1] * [1, -1] / np.linalg.norm(edge, axis=1, keepdims=True)
    offset = (section * normal).sum(1)
    return (xy @ normal.T - offset).max(axis=-1)


@lru_cache
def reporting_names():
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    return frozenset(
        p.GetName()
        for p in stage.GetPrimAtPath("/revotron_bimanual").GetChildren()
        if p.GetAttribute("physxContactReport:threshold").Get() == 0
    )


def check_support(rows, poses):
    """Only the horizontal playing surface, actual lip/liner and cup floor are legal."""
    require(rows, "Missing ball support")
    reports = np.asarray(rows)
    i = np.maximum(0, reports[:, 0].astype(int) - 1)
    mat = poses[i, 2]
    delta = (reports[:, 2:5] - poses[i, 1, :3]) * 1000
    normal = reports[:, 5:8]
    require(
        np.allclose(np.linalg.norm(normal, axis=1), 1, atol=1e-4)
        and np.linalg.norm(delta - RADIUS * normal, axis=1).max() <= RIGID_MM,
        "Support not on ball surface",
    )
    rot = Rotation.from_quat(mat[:, 3:]).inv()
    x, y, z = (rot.apply(reports[:, 2:5] - mat[:, :3]) * 1000).T
    r = np.hypot(x - CUP_X, y)
    up = -rot.apply(normal)[:, 2]
    flat = (abs(z) <= RIGID_MM) & (up > 0.995) & (r >= CUP_R - RIGID_MM)
    lip = (abs(r - CUP_R) < RIGID_MM) & (z >= -DEPTH - RIGID_MM) & (z <= RIGID_MM)
    floor = (abs(z + DEPTH) < RIGID_MM) & (up > 0.999) & (r <= CUP_R - RADIUS + RIGID_MM)
    deck = (x >= X_EXTENT[0]) & (x <= X_EXTENT[1]) & (abs(y) <= HALF_WIDTH)
    part = reports[:, 1]
    require(
        np.all(((part != 2) & deck & (flat | lip)) | ((part == 2) & floor)),
        "Side assistance or spurious lip or cup-floor contact",
    )


def check_grip(rows, club):
    """Check reported contact points against the moving rubber, in millimetres."""
    require(rows, "No grip contacts")
    reports = np.asarray(rows)
    pose = club[np.maximum(0, reports[:, 0].astype(int) - 1)]
    local = Rotation.from_quat(pose[:, 3:]).inv().apply(reports[:, 2:5] - pose[:, :3]) * 1000
    height = local[:, 2]
    low, high = GRIP_ENDS
    require(
        # Contact coordinates and poses come from independent float32 buffers.
        np.all((height >= low - 0.001) & (height <= high + 0.001))
        and np.all(np.where(reports[:, 1] == 1, height < GRIP_SPLIT, height > GRIP_SPLIT))
        and np.all(abs(paddle_distance(local[:, :2])) < 1),
        "Contact outside respective grip section",
    )
    thumb = local[reports[:, 5] == 1]
    require(
        (abs(thumb[:, 0]) <= 10).all() and (abs(thumb[:, 1] - GRIP_FRONT) <= RIGID_MM).all(),
        "Thumb contact off the flat front of the paddle",
    )
    # A diagonal grip brings the inside of the bent index against the rounded back.
    index = local[reports[:, 5] == 2]
    require((index[:, 1] < 0).all(), "Index must curl around the back of the paddle")


def contact_history(contacts, poses, names, elbow):
    """Keep every overlap for exclusion, only compressive fingertip forces for grip."""
    steps = len(poses)
    pairs = defaultdict(float)
    pads = np.zeros((steps, 2, 5))
    thumbs = np.zeros((steps, 2))
    palms = np.zeros_like(thumbs)
    plinth = np.zeros(steps)
    ground = np.zeros(steps)
    floor = np.zeros(steps)
    sole = np.zeros(steps)
    hits, support, grip = [], [], []
    sectors = {f"cup_{i:02}" for i in range(SECTORS) if i != SECTORS // 8}
    actors = set(names) | {*BODIES, "Floor"}
    for step, a, b, kind, force, depth, ca, cb, x, y, z, nx, ny, nz in contacts:
        require(a in actors and b in actors, "Unidentified contact actor")
        require(
            1 <= step <= steps
            and force >= 0
            and np.isfinite([force, depth, x, y, z, nx, ny, nz]).all(),
            "Invalid contact report",
        )
        i = step - 1
        pairs[a, b, kind] = max(pairs[a, b, kind], depth)
        if "golf" in (a, b):
            other, shape = (a, ca) if b == "golf" else (b, cb)
            require(other in ("green", "putter") and kind == "rigid", "Hand or obstacle hit ball")
            require((cb if b == "golf" else ca) == "sphere", "Unexpected ball shape")
            # Orient all normals from the ball towards its contact partner.
            if a == "golf":
                nx, ny, nz = -nx, -ny, -nz
            if other == "putter":
                require(shape == "face", "Ball touched a non-striking part of putter")
                hits.append((i, force, x, y, z, nx, ny, nz))
            else:
                require(
                    shape in ("backing", "fairway") or shape in sectors,
                    "Ball rebounded off border",
                )
                part = 2 if shape == "backing" else int(shape in sectors)
                support.append((i, part, x, y, z, nx, ny, nz))
                if part == 2:
                    floor[i] += force
                else:
                    ground[i] += force
        elif "putter" in (a, b):
            other, part = (b, ca) if a == "putter" else (a, cb)
            if other == "green":
                surface = cb if a == "putter" else ca
                require(
                    kind == "rigid"
                    and part == "head"
                    and (surface == "fairway" or surface in sectors)
                    and abs(z - ORIGIN[2]) * 1000 <= RIGID_MM
                    and abs(nz) > 0.999,
                    "Club support outside the horizontal turf",
                )
                sole[i] += force
            else:
                require(part == "grip", "Hand outside rubber grip")
                if other in PALMS:
                    hand = PALMS[other]
                    surface = cb if a == "putter" else ca
                    require(kind == "rigid" and surface == "palm_rubber", "Wrong palm surface")
                    palms[i, hand] += force
                elif other in THUMB_BASES:
                    require(kind == "rigid", "Unexpected thumb contact")
                    hand = THUMB_BASES[other]
                elif other in INDEX_LINKS:
                    require(kind == "rigid", "Unexpected index contact")
                    hand = INDEX_LINKS[other]
                else:
                    require(other in FINGERS, "Non-hand grip contact")
                    hand, finger = FINGERS[other]
                    # Neither the palm nor a hard shell substitutes for a soft tip.
                    if finger == 0:
                        thumbs[i, hand] += force
                    if kind == "soft":
                        pads[i, hand, finger] += force
                region = 2 if other in INDEX_LINKS else int(other.endswith("_thumb_DIP_Link"))
                grip.append((i, hand, x, y, z, region))
        elif {a, b} == {"green", "Floor"}:
            require(
                kind == "rigid"
                and (ca if a == "green" else cb) in ("plinth", "foot")
                and abs(z) * 1000 <= RIGID_MM
                and abs(nz) > 0.999,
                "Invalid platform support",
            )
            plinth[i] += force
        else:
            require(a in names or b in names, "Unexpected object contact")
    safety = verify_motion(elbow, pairs, set(names), elbow_m=ELBOW_M, worktops=("Floor", "green"))
    require(np.all(plinth > 0), "Unsupported green")
    check_support(support, poses)
    check_grip(grip, poses[:, 0])
    require(hits, "No strike")
    return pads, thumbs, palms, sole, ground, floor, np.asarray(hits), safety


def strike(hits, club, golf, ball, velocity):
    """Allow one missing report inside an impact lasting at most 1/60 second."""
    i = hits[:, 0].astype(int)
    first, last = int(i.min()), int(i.max())
    require(first >= HZ // 2 and last < len(club) - 1, "Incomplete impact window")
    require(np.diff(np.unique(i)).max(initial=0) <= 2, "Second strike")
    require(last - first + 1 <= SUBSTEPS, "Sustained push")
    # Contact points refer to the surface at the start of the substep.
    rot = ADDRESS * Rotation.from_quat(club[i - 1, 3:]).inv()
    local = rot.apply(hits[:, 2:5] - club[i - 1, :3]) * 1000
    normal = rot.apply(hits[:, 5:8])
    require(
        np.all(abs(local[:, 0] - FACE_X) <= RIGID_MM)
        and np.all(abs(local[:, 1]) < 45)
        and np.all((local[:, 2] > 2) & (local[:, 2] < 26))
        and np.all(normal[:, 0] > 0.995)
        and np.all(hits[:, 5] > 0.995)
        and np.linalg.norm(
            (hits[:, 2:5] - golf[i - 1, :3]) * 1000 - RADIUS * hits[:, 5:8], axis=1
        ).max()
        < RIGID_MM,
        "Impact outside flat striking face",
    )
    # Independent geometric test for separation, even if a contact is missing.
    follow = slice(last, last + HZ // 10 + 1)
    centre = Rotation.from_quat(club[follow, 3:]).inv().apply(golf[follow, :3] - club[follow, :3])
    gap = FACE_X - RADIUS - centre[:, 0] * 1000
    require(
        len(gap) == HZ // 10 + 1
        and np.all(gap[1:] > 0)
        and np.all(np.diff(gap) > 0)
        and gap[-1] > 10,
        "Ball did not separate cleanly from putter",
    )
    impulse = hits[:, 1].sum() / HZ
    launch = np.linalg.norm(velocity[last, :2])
    require(
        150 < launch < 1100
        and velocity[last, 0] < -0.96 * launch
        and 0.75 < impulse / (MASSES[1] * launch / 1000) < 1.3,
        "Missing forward impulse or implausible launch",
    )
    require(
        np.linalg.norm(ball[:first] - [START, 0, RADIUS], axis=1).max() < RIGID_MM
        and np.linalg.norm(velocity[:first, :3], axis=1).max() < 2,
        "Ball not stationary before strike",
    )
    return (
        first,
        last,
        {
            "strike_steps": [first + 1, last + 1],
            "contact_ms": (last - first + 1) * 1000 / HZ,
            "impulse_ns": float(impulse),
            "launch_mm_s": float(launch),
            "gap_after_100ms_mm": float(gap[-1]),
            "face_point_mm": local[0].tolist(),
        },
    )


@lru_cache
def head_vertices():
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / f"{TASK}_physics.usdc"))
    head = stage.GetPrimAtPath("/Objects/putter/head")
    return np.asarray(head.GetAttribute("points").Get(), dtype=float)


@lru_cache
def collision_mesh(name, part=None):
    """Submitted triangles in link coordinates (mm), before convex cooking."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    link = stage.GetPrimAtPath("/revotron_bimanual/" + name)
    cache = UsdGeom.XformCache()
    points, faces = [], []
    offset = 0
    for prim in Usd.PrimRange(link):
        if prim.IsA(UsdGeom.Mesh) and (part is None or part in str(prim.GetPath())):
            m = np.asarray(cache.ComputeRelativeTransform(prim, link)[0])
            xyz = np.asarray(prim.GetAttribute("points").Get())
            points.append(xyz @ m[:3, :3] + m[3, :3])
            indices = np.asarray(prim.GetAttribute("faceVertexIndices").Get())
            faces.append(indices.reshape(-1, 3) + offset)
            offset += len(xyz)
    return np.concatenate(points) * 1000, np.concatenate(faces)


@lru_cache
def skin(name, part):
    from scipy.spatial import ConvexHull

    pts, _ = collision_mesh(name, part)
    return pts[ConvexHull(pts).vertices]


def in_frame(local, body, frame):
    inv = Rotation.from_quat(frame[:, 3:]).inv()
    rot = inv * Rotation.from_quat(body[:, 3:])
    centre = inv.apply(body[:, :3] - frame[:, :3]) * 1000
    return local @ rot.as_matrix().transpose(0, 2, 1) + centre[:, None, :]


def palm_seat(side, hand, club, fingers, joints, loads, strike_end):
    """Audit the rubber skin, joint closure and angular coverage at every substep."""
    points = skin(side + "_hand_base_link", "_palm_rubber_link/")
    mesh = in_frame(points, hand, club)
    xy = mesh[:, :, :2]
    # A rubber vertex inside every half-plane certifies a zero gap. Bound
    # temporary storage independently of the number of recorded substeps.
    distance = np.concatenate([paddle_distance(xy[i : i + 32]) for i in range(0, len(xy), 32)])
    z = mesh[:, :, 2]
    valid = (z >= GRIP_ENDS[0]) & (z <= GRIP_ENDS[1])
    distance[~valid] = np.inf
    nearest = np.arange(len(hand)), distance.argmin(axis=1)
    gap = np.maximum(distance[nearest], 0)
    require(gap.max() == 0, "Palm lifted off grip on " + side)
    # Measure DIP bearings around the shaft relative to the seated palm.
    ray = xy[nearest]
    mat = Rotation.from_quat(club[:, 3:]).as_matrix()
    tips = ((fingers[:, 1:, :3] - club[:, None, :3]) @ mat)[:, :, :2]
    cosine = np.einsum("ni,nki->nk", ray, tips) / (
        np.linalg.norm(ray, axis=1)[:, None] * np.linalg.norm(tips, axis=2)
    )
    bearing = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    flex = joints[:, 12:].reshape(-1, 4, 4)[:, :, 1:]
    # The diagonal shaft crosses the index at its root. Its MCP stays more
    # open than the little finger's, while its PIP and DIP flex further.
    require(
        (flex > [0.55, 0.8, 0.4]).all()
        and flex.sum(2).min() > 3.1
        and bearing.min() > 100
        and (tips[:, :, 1] < 0).all(),
        "Fingertip pinch or incomplete wrap on " + side,
    )
    # The DIP origin sits behind the curved fingertip. Check the actual arc
    # reached by each rubber pad in contact with the sleeve at every substep.
    wrap = []
    for j, digit in enumerate(DIGITS[1:], 1):
        pad = skin(f"{side}_{digit}_DIP_Link", "_DIP_rubber_link/")
        vertices = in_frame(pad, fingers[:, j], club)
        xy = vertices[:, :, :2]
        seated = np.concatenate(
            [paddle_distance(xy[i : i + 64]) <= 0 for i in range(0, len(xy), 64)]
        )
        seated &= (vertices[:, :, 2] >= GRIP_ENDS[0]) & (vertices[:, :, 2] <= GRIP_ENDS[1])
        cosine = np.einsum("ni,nki->nk", ray, xy) / (
            np.linalg.norm(ray, axis=1)[:, None] * np.linalg.norm(xy, axis=2)
        )
        least = np.where(seated, cosine, 1).min(1)
        angle = np.degrees(np.arccos(np.clip(least, -1, 1))).min()
        require(angle > 105, f"Incomplete pad wrap on {side} {digit}")
        wrap.append(float(angle))
    # Each 60 Hz command must carry compressive palm load from address
    # through the last impact substep. During follow-through the load can
    # shift back to the fingers. Keep checking the seat and MT throughout.
    force = loads.reshape(-1, SUBSTEPS).mean(1)
    through = force[: strike_end // SUBSTEPS + 1]
    require(through.min() > 0.05 and force.mean() > 0.25, "Missing palm load on " + side)
    return {
        "max_palm_gap_mm": float(gap.max()),
        "min_palm_load_through_strike_n": float(through.min()),
        "mean_palm_load_n": float(force.mean()),
        "loaded_palm_ticks": int((force > 0.05).sum()),
        "grip_ticks": len(force),
        "min_dip_bearing_deg": bearing.min(0).tolist(),
        "min_wrap_deg": wrap,
        "min_flex_rad": flex.min(0).tolist(),
    }


def hand_spacing(links, names):
    """Measure the closest opposing surfaces, including both wrist connectors."""
    import fcl

    def surfaces(side):
        for j, name in enumerate(names):
            if name == side + "_connector_tip":  # coordinate frame without a mesh
                continue
            if not (name.startswith(side + "_") or name == "Link7_" + side[0].upper()):
                continue
            points, faces = collision_mesh(name)
            pose = links[:, j]
            rot = Rotation.from_quat(pose[:, 3:]).as_matrix()
            pos = pose[:, :3] * 1000
            # A projected local box bounds each mesh throughout the stroke.
            low, high = points.min(0), points.max(0)
            centre = pos + rot @ ((low + high) / 2)
            half = abs(rot) @ ((high - low) / 2)
            mesh = fcl.BVHModel()
            mesh.beginModel(len(faces), len(points))
            mesh.addSubModel(points, faces)
            mesh.endModel()
            radius = np.linalg.norm(points, axis=1).max()
            yield centre, half, fcl.CollisionObject(mesh), rot, pos, radius

    distance = np.full(len(links), np.inf)
    left, right = (list(surfaces(side)) for side in SIDES)
    for a, ha, first, ra, pa, radius in left:
        for b, hb, second, rb, pb, _ in right:
            gap = np.maximum(abs(a - b) - ha - hb, 0)
            limit = np.minimum(distance, 6)
            candidates = np.sum(gap**2, axis=1) <= limit**2
            if not candidates.any():
                continue
            # In the right link's frame, bound the displacement of every
            # left vertex since the first sample. Only omit a pair when
            # even that bound cannot close the measured gap.
            inv = rb.transpose(0, 2, 1)
            r = inv @ ra
            p = np.einsum("nij,nj->ni", inv, pa - pb)
            first.setTransform(fcl.Transform(r[0], p[0]))
            start = fcl.distance(first, second)
            motion = np.linalg.norm(p - p[0], axis=1)
            motion += radius * np.linalg.norm(r - r[0], axis=(1, 2))
            candidates &= start - motion <= limit
            for i in np.flatnonzero(candidates):
                first.setTransform(fcl.Transform(r[i], p[i]))
                distance[i] = min(distance[i], fcl.distance(first, second))
    require(np.all((distance >= 4) & (distance <= 6)), "Hands must be adjacent on the same grip")
    return [float(distance.min()), float(distance.max())]


def check_reach(links, names, joints, phases):
    """Integrate measured hand rotations through closure, including the approach."""
    stages = [label for label, _ in groupby(phases)]
    require(
        stages[:6] == ["Ready", "Reach", "Surround grip", "Close hands", "Lift", "Address"],
        "Missing or out-of-order reach phases",
    )
    stop = list(phases).index("Lift") * SUBSTEPS
    result = {}
    for j, side in enumerate(SIDES):
        hand = links[:, names.index(side + "_hand_base_link")]
        rotation = Rotation.from_quat(hand[:, 3:])
        # Summing successive SO(3) distances catches a turn that cancels out
        # at the endpoints and is invariant to the signs of the quaternions.
        increments = rotation[1:stop] * rotation[: stop - 1].inv()
        travel = np.degrees(increments.magnitude().sum())
        inward = (1 - 2 * j) * rotation.as_matrix()[:, 0, 0]
        elbow = links[:stop, names.index("Link4_" + side[0].upper()), 2]
        require(travel <= MAX_REACH_DEG, "Excessive hand rotation during reach on " + side)
        require(inward.min() >= MIN_PALM_IN, "Palm turned outward on " + side)
        require(elbow.max() <= ELBOW_M, "High elbow during reach on " + side)
        require(np.max(joints[:, j, 3]) <= 0, "Reversed elbow on " + side)
        result[side] = {
            "rotation_deg": float(travel),
            "min_inward": float(inward[:stop].min()),
            "max_elbow_m": float(elbow.max()),
            "min_inward_full_run": float(inward.min()),
            "max_elbow_joint_deg": float(np.degrees(joints[:, j, 3].max())),
        }
    return {"steps": [1, stop], **result}


def arm_alignment(side, links, names, axes):
    """Measure bend at the wrist and finger order from the actual link origins."""
    sign = 1 if side == "left" else -1
    suffix = side[0].upper()
    hand = links[:, names.index(side + "_hand_base_link")]
    basis = Rotation.from_quat(hand[:, 3:]).as_matrix()
    palm, web, fingers = basis[:, :, 0], -sign * basis[:, :, 1], basis[:, :, 2]
    elbow = links[:, names.index("Link4_" + suffix), :3]
    wrist = links[:, names.index("Link7_" + suffix), :3]
    forearm = wrist - elbow
    length = np.linalg.norm(forearm, axis=1)
    require(np.allclose(length, 0.31452, atol=0.001), "Invalid forearm length")
    cosine = np.sum(forearm * fingers, axis=1) / length
    bend = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    along = -np.sum(fingers * axes, axis=1)
    require(
        bend.max() <= MAX_WRIST_DEG and along.min() >= 0.65 and elbow[:, 2].max() <= ELBOW_M,
        "Forearm must extend naturally into the grip on " + side,
    )
    require(
        np.all(abs(palm[:, 2]) <= 0.25)
        and np.all(sign * palm[:, 0] >= 0.75)
        and np.all(web[:, 2] <= -0.08),
        "Palm or thumb web inverted on " + side,
    )
    knuckles = links[:, [names.index(f"{side}_{d}_MCP_Link") for d in DIGITS[1:]], :3]
    heights = np.einsum("nki,ni->nk", knuckles, axes)
    drop = (knuckles[:, 3, 2] - knuckles[:, 0, 2]) * 1000
    require(
        (np.diff(heights, axis=1) > 0).all() and drop.min() > 0,
        "Knuckles inverted on shaft on " + side,
    )
    return {
        "max_wrist_bend_deg": float(bend.max()),
        "max_elbow_m": float(elbow[:, 2].max()),
        "min_hand_to_head_cos": float(along.min()),
        "min_inward": float((sign * palm[:, 0]).min()),
        "max_web_z": float(web[:, 2].max()),
        "min_index_drop_mm": float(drop.min()),
    }


def prayer_grip(club, links, names, joints):
    """Measure opposing palms and both thumb segments in the moving shaft frame."""
    inv = Rotation.from_quat(club[:, 3:]).inv()
    axis = inv.as_matrix()[:, 2]
    palms = []
    result = {}
    for j, side in enumerate(SIDES):
        hand = links[:, names.index(side + "_hand_base_link")]
        normal = (inv * Rotation.from_quat(hand[:, 3:])).as_matrix()[:, :, 0]
        require((normal[:, 0] * (1 - 2 * j) >= 0.75).all(), "Palm on wrong side of shaft")
        palms.append(normal)
        mcp, pip, dip = (
            links[:, names.index(f"{side}_thumb_{joint}_Link")] for joint in ("MCP", "PIP", "DIP")
        )
        segments = np.stack((pip[:, :3] - mcp[:, :3], dip[:, :3] - pip[:, :3]), axis=1)
        lengths = np.linalg.norm(segments, axis=2)
        require(np.allclose(lengths, [0.0426, 0.032], atol=0.001), "Invalid thumb link lengths")
        down = -np.einsum("nki,ni->nk", segments, axis) / lengths
        # The distal long axis is local -Y on the left and +Y on the right.
        distal = (inv * Rotation.from_quat(dip[:, 3:])).as_matrix()[:, :, 1] * (2 * j - 1)
        flexion = abs(joints[:, j, 10:12]).max(0)
        require(
            (down >= 0.80).all()
            and (-distal[:, 2] >= 0.80).all()
            and (flexion < [0.4, 0.25]).all(),
            "Thumb must extend down the shaft on " + side,
        )
        start = inv.apply(pip[:, :3] - club[:, :3]) * 1000
        end = inv.apply(dip[:, :3] - club[:, :3]) * 1000
        # The thumb approaches from the side. The distal pad runs over
        # the flat, with its contact measured separately by check_grip.
        spine = np.stack((end, end + distal * 25), axis=1)
        offset = spine[:, :, 1] - GRIP_FRONT
        require(
            (abs(spine[:, :, 0]) < 10).all()
            and (start[:, 1] > GRIP_FRONT).all()
            and ((offset > 4) & (offset < 15)).all(),
            "Thumb not centred on paddle on " + side,
        )
        result[side] = {
            "min_thumb_down_cos": [*down.min(0).tolist(), float(-distal[:, 2].max())],
            "max_thumb_flex_rad": flexion.tolist(),
            "max_thumb_offset_mm": float(abs(spine[:, :, 0]).max()),
        }
    dot = np.sum(palms[0] * palms[1], axis=1)
    require(dot.max() <= -0.45, "Palms must face each other")
    return float(dot.max()), result


def hold_and_swing(poses, links, names, phases, pads, thumbs, palms, joints, sole, first, last):
    """Measure the shared address, draw-back, strike and finish on the actual club."""
    club = poses[:, 0]
    local = (club[:, :3] - ORIGIN) * 1000
    orientation = Rotation.from_quat(club[:, 3:])
    axes = orientation.as_matrix()[:, :, 2]
    labels = np.repeat(phases, SUBSTEPS)
    address, back, swing, finish = (
        np.flatnonzero(labels == label)
        for label in ("Address", "Backswing", "Putt", "Follow through")
    )
    require(
        all(
            len(block) and (np.diff(block) == 1).all() for block in (address, back, swing, finish)
        )
        and address[-1] + 1 == back[0]
        and back[-1] + 1 == swing[0]
        and swing[-1] + 1 == finish[0]
        and swing[0] < first <= last < finish[-1],
        "Missing stroke phases",
    )
    x = local[:, 0]
    at_rest = int(address[-1])
    turn = int(back[0] + np.argmax(x[back[0] : first]))
    follow = float(x[first - 1] - x[last : finish[-1] + 1].min())
    require(
        2 < x[at_rest] + FACE_X - START - RADIUS < 32
        and x[turn] - x[at_rest] > 30
        and x[turn] - x[first - 1] > 35
        and turn + HZ // 10 < first
        and x[first - 1] - x[first - 5] < -1
        and follow > 4,
        "Missing address, backswing or follow-through",
    )
    work = slice(int(address[0]), int(finish[-1]) + 1)
    # Measure from the lowest actual vertex, including heel/toe tilt. The
    # shaft origin alone would miss a corner dragging through the pile.
    mat = poses[:, 2]
    up = Rotation.from_quat(mat[:, 3:]).as_matrix()[:, :, 2]
    normal = orientation.inv().apply(up)
    clearance = 1000 * (
        np.sum((club[:, :3] - mat[:, :3]) * up, axis=1) + (normal @ head_vertices().T).min(axis=1)
    )
    sole_up = ADDRESS.inv().apply([0, 0, 1])
    tilt = np.rad2deg(np.arccos(np.clip(normal @ sole_up, -1, 1)))
    require(
        clearance[at_rest] < 2 and tilt[at_rest] < 2 and clearance[first] < 6 and tilt[first] < 3,
        "Mallet must address the ball low and square",
    )
    require(
        work.stop - work.start > HZ
        and not sole[work].any()
        and (clearance[work] > 0).all()
        and local[-1, 2] > 20
        and np.linalg.norm(local[-HZ:] - local[-1], axis=1).max() < 2,
        "Sole dragged or club not lifted clear and held",
    )
    grip = pads[work]
    count = (grip > 0.005).sum(2)
    require(
        count.min() >= 3 and grip.sum(2).min() > 0.25 and thumbs[work].min() > 0.005,
        "Both hands must load at least three fingertips on grip",
    )
    palm_dot, thumbs_down = prayer_grip(club[work], links[work], names, np.asarray(joints)[work])
    posture = {}
    heights = []
    hand_centres = []
    adjacent = []
    # Compare each hand with the club frame, not a vertical through the
    # travelling head. A shoulder-height pivot sweeps the head further.
    stroke = slice(at_rest, int(finish[-1]) + 1)
    backswing = x[turn] - x[at_rest]
    require(
        local[turn, 2] > local[at_rest, 2] + 1
        and local[turn, 2] > local[first - 1, 2]
        and axes[turn, 0] < axes[at_rest, 0] - 0.025,
        "Missing rising pendulum arc",
    )
    for j, side in enumerate(SIDES):
        sign = 1 - 2 * j
        hand = links[:, names.index(side + "_hand_base_link")]
        verify_hand_posture(hand[:, 3:], side, min_down=-0.25)
        posture[side] = verify_hand_posture(
            hand[:, 3:],
            side,
            np.arange(len(club)) >= work.start,
            tool_axes=-axes,
            min_overhand=None,
            min_down=-0.25,
            min_inward=0.75,
            min_web_cos=0.35,
        )
        posture[side].update(arm_alignment(side, links[work], names, axes[work]))
        rel = orientation[work].inv().apply(hand[work, :3] - club[work, :3]) * 1000
        heights.append(rel[:, 2])
        require((sign * rel[:, 0] < -GRIP_RADIUS).all(), "Hands not on opposite sides")
        wrist = orientation[stroke].inv() * Rotation.from_quat(hand[stroke, 3:])
        drift = np.rad2deg((wrist * wrist[0].inv()).magnitude()).max()
        elbow = links[:, names.index("Link4_" + side[0].upper()), :3]
        travel = 1000 * (hand[turn, 0] - hand[at_rest, 0])
        require(
            drift < 8
            and 0.15 * backswing < travel < 0.7 * backswing
            and elbow[turn, 0] - elbow[at_rest, 0] > 0.005,
            "Arms must swing together with quiet wrists",
        )
        posture[side]["wrist_drift_deg"] = float(drift)
        posture[side]["hand_travel_mm"] = float(travel)
        posture[side].update(thumbs_down[side])
        fingers = links[work][:, [names.index(f"{side}_{d}_DIP_Link") for d in DIGITS]]
        along = np.einsum("ijk,ik->ij", fingers[:, :, :3] - club[work, None, :3], axes[work]) * 1000
        require(np.all(np.diff(along[:, 1:], axis=1) > 0), "Fingers inverted on shaft")
        posture[side].update(
            palm_seat(
                side,
                hand[work],
                club[work],
                fingers,
                np.asarray(joints)[work, j],
                palms[work, j],
                last - work.start,
            )
        )
        hand_centres.append(along[:, 1:].mean(axis=1))
        adjacent.append(along[:, 1 if side == "left" else 4])
    spacing = hand_centres[0] - hand_centres[1]
    separation = adjacent[0] - adjacent[1]
    lead = links[work, names.index("left_index_MCP_Link"), :3]
    trail = links[work, names.index("right_little_MCP_Link"), :3]
    require(
        np.all(separation > 0)
        and np.all(np.sum((lead - trail) * axes[work], axis=1) > 0)
        and np.all(heights[0] > heights[1])
        and min(h.min() for h in heights) > GRIP_ENDS[0]
        and max(h.max() for h in heights) < GRIP_ENDS[1],
        "Hands must be adjacent on the same grip",
    )
    return {
        "work_steps": [work.start + 1, work.stop],
        "min_fingers": count.min(0).tolist(),
        "min_thumb_load_n": thumbs[work].min(0).tolist(),
        "min_pad_load_n": grip.sum(2).min(0).tolist(),
        "grip_spacing_mm": [float(spacing.min()), float(spacing.max())],
        "max_palm_dot": palm_dot,
        "hand_spacing_mm": hand_spacing(links[work], names),
        "adjacent_dip_mm": [float(separation.min()), float(separation.max())],
        "arc_rise_mm": float(local[turn, 2] - local[at_rest, 2]),
        "address_step": at_rest + 1,
        "address_clearance_mm": float(clearance[at_rest]),
        "impact_clearance_mm": float(clearance[first]),
        "address_tilt_deg": float(tilt[at_rest]),
        "impact_tilt_deg": float(tilt[first]),
        "min_clearance_mm": float(clearance[work].min()),
        "turn_step": turn + 1,
        "backswing_mm": float(x[turn] - x[at_rest]),
        "follow_through_mm": follow,
        "posture": posture,
    }


def free_roll(ball, quat, velocity, ground, last):
    """Distinguish the brief skid after impact from rolling without slip."""
    # Include the flat surround up to the first crossing of the actual rim.
    end = np.flatnonzero(np.hypot(ball[:, 0] - CUP_X, ball[:, 1]) < CUP_R)
    require(len(end) and end[0] > last + 2, "Ball never approached cup")
    stop = int(end[0])
    free = slice(last + 1, stop)
    p = ball[free]
    vel = velocity[free]
    require(
        (ground[free] > 0).all()
        and np.max(abs(p[:, 2] - RADIUS)) < RIGID_MM
        and np.max(abs(p[:, 1])) < CUP_R - RADIUS,
        "Left the flat green or missed the line",
    )
    delta = np.diff(p[:, :2], axis=0)
    speed = np.linalg.norm(vel[:, :2], axis=1)
    require(
        np.all(delta[:, 0] < 0)
        and np.linalg.norm(velocity[last, :2] - vel[0, :2]) < 9
        and np.linalg.norm(delta * HZ - vel[1:, :2], axis=1).max() < 4
        and np.all(np.diff(speed) < 1)
        and np.linalg.norm(np.diff(vel[:, :2], axis=0), axis=1).max() < 9,
        "Discontinuous, assisted or reversed roll",
    )
    rotations = Rotation.from_quat(quat[free])
    turn = (rotations[1:] * rotations[:-1].inv()).as_rotvec()
    rolled = RADIUS * np.column_stack((turn[:, 1], -turn[:, 0]))
    slip = np.linalg.norm(rolled - delta, axis=1) / np.linalg.norm(delta, axis=1)
    # Only a contiguous initial skid can be omitted. A late slide invalidates
    # the measured rolling distance, even if total angular travel looks right.
    start = int(np.flatnonzero(slip > 0.15).max(initial=-1) + 1)
    distance = p[start, 0] - p[-1, 0]
    require(start <= 0.12 * HZ and distance >= 550, "Insufficient true free rolling")
    arc = -rolled[start:, 0].sum()
    require(
        0.95 <= arc / distance <= 1.05
        and np.ptp(speed[start:]) <= 0.1 * speed[start]
        and np.linalg.norm(turn * HZ - vel[1:, 3:], axis=1).max() < 0.1,
        "Sliding or inconsistent angular velocity",
    )
    return {
        "free_steps": [last + 2, stop],
        "skid_ms": start * 1000 / HZ,
        "rolling_steps": [last + start + 2, stop],
        "free_mm": float(p[0, 0] - p[-1, 0]),
        "rolling_mm": float(distance),
        "rolling_ratio": float(arc / distance),
        "max_slip_fraction": float(slip[start:].max()),
        "rolling_speed_mm_s": float(speed[start]),
    }


def in_cup(ball, velocity, floor, last):
    """A drop below the lip followed by two full seconds at the bottom."""
    distance = np.linalg.norm(ball[:, :2] - [CUP_X, 0], axis=1)
    down = np.flatnonzero(ball[:, 2] < 0)
    require(len(down) and down[0] > last, "Ball never dropped below cup rim")
    inside = int(down[0])
    # No redirection between the end of the measured roll and the drop.
    rim = np.flatnonzero(distance < CUP_R)
    require(len(rim) and last < rim[0] < inside, "Missing rim crossing")
    drop = slice(int(rim[0]) - 1, inside + 1)
    require(
        np.all(np.diff(ball[drop, 0]) < 0)
        and np.max(np.diff(ball[drop, 2])) < 0.1
        and np.linalg.norm(np.diff(velocity[drop, :2], axis=0), axis=1).max() < 9,
        "Ball deflected before entry",
    )
    landed = np.flatnonzero(floor > 0)
    require(
        len(landed)
        and inside < landed[0] < len(ball) - 2 * HZ
        and np.all(distance[inside:] <= CUP_R - RADIUS + RIGID_MM)
        and np.all(ball[inside:, 2] < 0)
        and np.all(ball[:, 2] >= RADIUS - DEPTH - RIGID_MM),
        "Missing genuine cup entry or bottom contact",
    )
    end = slice(-2 * HZ - 1, None)
    drift = np.linalg.norm(ball[end] - ball[-1], axis=1).max()
    speed = np.linalg.norm(velocity[end, :3], axis=1).max()
    spin = np.linalg.norm(velocity[end, 3:], axis=1).max()
    require(
        (floor[end] > 0).all()
        and np.max(abs(ball[end, 2] - (RADIUS - DEPTH))) < RIGID_MM
        and drift < 0.5
        and speed < 1
        and spin < 0.05,
        "Ball not settled on cup floor for two seconds",
    )
    return {
        "rim_step": int(rim[0]) + 1,
        "below_lip_step": inside + 1,
        "bottom_step": int(landed[0]) + 1,
        "final_mm": ball[-1].tolist(),
        "rest_steps": [len(ball) - 2 * HZ, len(ball)],
        "rest_drift_mm": float(drift),
        "rest_speed_mm_s": float(speed),
        "rest_spin_rad_s": float(spin),
    }


def verify(
    *,
    poses,
    velocities,
    links,
    joints,
    names,
    contacts,
    masses,
    materials,
    phases,
    plan_ticks,
    steps,
):
    """Validate a complete run independently of joint targets and Viewer playback."""
    poses, velocities, links = (np.asarray(a, dtype=float) for a in (poses, velocities, links))
    names = list(names)
    require(
        steps == plan_ticks * SUBSTEPS
        and plan_ticks == len(phases)
        and steps > 3 * HZ
        and len(names) == 66
        and set(names) == reporting_names(),
        "Missing 480 Hz trace or reporting links",
    )
    for data, count in ((poses, len(BODIES)), (links, len(names))):
        require(
            data.shape == (steps, count, 7)
            and np.isfinite(data).all()
            and np.allclose(np.linalg.norm(data[:, :, 3:], axis=2), 1, atol=1e-5),
            "Invalid rigid poses",
        )
    require(
        np.shape(joints) == (steps, 2, 28) and np.isfinite(joints).all(),
        "Missing 56-DoF measurements",
    )
    reach = check_reach(links, names, np.asarray(joints), phases)
    require(
        velocities.shape == (steps, len(BODIES), 6) and np.isfinite(velocities).all(),
        "Invalid body velocities",
    )
    require(np.shape(masses) == (3,) and np.allclose(masses, MASSES), "Unexpected masses")
    # Tensor shape order can differ from USD sibling order.
    expected = [[METAL] * 5 + [GRIP], [BALL], [BACKING] * 3 + [WOOD] * 5 + [TURF] * SECTORS]
    require(
        len(materials) == len(expected)
        and all(
            np.shape(got) == np.shape(want) and np.allclose(sorted(map(tuple, got)), sorted(want))
            for got, want in zip(materials, expected, strict=True)
        ),
        "Unexpected contact materials",
    )
    club, golf, mat = poses.transpose(1, 0, 2)
    tilt = Rotation.from_quat(mat[:, 3:])
    shift = np.linalg.norm(mat[:, :3] - ORIGIN, axis=1) * 1000
    require(
        shift.max() < RIGID_MM and tilt.magnitude().max() < 0.0005,
        "Mat moved or tilted",
    )
    ball = tilt.inv().apply(golf[:, :3] - mat[:, :3]) * 1000
    velocity = velocities[:, 1].copy()
    velocity[:, :3] *= 1000
    require(
        np.linalg.norm((club[0, :3] - ORIGIN) * 1000 - [PARK, 0, 0]) < RIGID_MM
        and np.linalg.norm(np.diff(ball, axis=0), axis=1).max() < 3
        and np.linalg.norm(np.diff(club[:, :3], axis=0), axis=1).max() < 0.003,
        "Invalid placement or discontinuous motion",
    )
    elbow = links[:, [names.index("Link4_L"), names.index("Link4_R")], 2].max()
    pads, thumbs, palms, sole, ground, floor, hits, safety = contact_history(
        contacts, poses, names, elbow
    )
    first, last, impact = strike(hits, club, golf, ball, velocity)
    require((ground[:first] > 0).all(), "No flat support before impact")
    grip = hold_and_swing(
        poses, links, names, phases, pads, thumbs, palms, joints, sole, first, last
    )
    roll = free_roll(ball, golf[:, 3:], velocity, ground, last)
    rest = in_cup(ball, velocity, floor, last)
    return {
        "reach": reach,
        **impact,
        **grip,
        **roll,
        **rest,
        "mat_shift_mm": float(shift.max()),
        "safety": safety,
    }


def verify_mt(
    *,
    steps,
    sensor_steps,
    targets,
    matrix_error,
    depth_mm,
    marker_mm,
    pressure,
    regions,
    optical_steps,
    result,
    ticks,
):
    """Match the 60 Hz displayed poses, raw MT depth and 451 pressure channels."""
    expected = np.arange(1, ticks + 1) * SUBSTEPS
    require(
        np.array_equal(steps, expected)
        and np.array_equal(sensor_steps, np.column_stack((expected, expected)))
        and np.shape(matrix_error) == (ticks,)
        and np.isfinite(matrix_error).all()
        and np.min(matrix_error) >= 0
        and np.max(matrix_error) < 2e-6,
        "MT and displayed physics out of sync",
    )
    require(
        np.shape(targets) == (ticks, 2)
        and (np.asarray(targets) == "/World/Objects/putter").all(),
        "Wrong MT target",
    )
    depth, markers, values = map(np.asarray, (depth_mm, marker_mm, pressure))
    require(
        depth.shape == markers.shape == (ticks, 2, 5)
        and values.shape == (ticks, 2, 451)
        and np.shape(regions) == (2, 451)
        and all(np.isfinite(a).all() and np.min(a) >= 0 for a in (depth, markers, values)),
        "Invalid MT readings",
    )
    start, stop = result["work_steps"]
    work = (expected >= start) & (expected <= stop)
    require(work.any() and stop <= expected[-1], "Missing MT grip window")
    counts = np.asarray(optical_steps)
    require(
        counts.shape == (ticks, 2)
        and np.issubdtype(counts.dtype, np.integer)
        and np.all(np.diff(counts[work], axis=0) == 1)
        and np.all(counts[work] > 0),
        "Stale MT optical frame",
    )
    metrics = {
        "lag_ticks": 0,
        "work_ticks": int(work.sum()),
        "matrix_error": float(np.max(matrix_error)),
    }
    for hand, side in enumerate(SIDES):
        tips = []
        for finger in DIGITS:
            mask = np.asarray(regions[hand]) == finger + "_tip"
            require(mask.any(), "Missing MT fingertip region")
            tips.append(values[:, hand, mask].max(1))
        tip = np.column_stack(tips)
        live = (depth[work, hand] > 0.15) & (tip[work] > 0) & (markers[work, hand] > 0)
        count = live.sum(1)
        require(count.min() >= 3, "Insufficient simultaneous MT fingers on " + side)
        palm = np.asarray(regions[hand]) == "palm"
        require(palm.any(), "Missing MT palm region")
        response = values[work, hand][:, palm].max(1)
        require(response.min() > 0.02, "No MT palm pressure on " + side)
        metrics[side] = {
            "min_palm_pressure": float(response.min()),
            "peak_palm_pressure": float(response.max()),
            "min_fingers": int(count.min()),
            "peak_depth_mm": float(depth[work, hand].max()),
            "peak_pressure": float(tip[work].max()),
            "min_third_pressure": float(np.sort(tip[work] * live, axis=1)[:, -3].min()),
            "min_third_depth_mm": float(np.sort(depth[work, hand] * live, axis=1)[:, -3].min()),
        }
    return metrics
