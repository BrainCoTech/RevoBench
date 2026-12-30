"""Replay the entire measured trajectory, including settling and release, at 480 Hz."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from .safety import require, verify_hand_posture, verify_motion

TASK = 'proposal_21_separate_nested_cups'
BODIES = ('cup_b_1', 'cup_a_1')
VISIBLE = ('cup_b_1', 'cup_a_1')
SCALES = (1.0, 1.0)
BOUNDS = [[[-3.1066997051239014, 3.1066997051239014], [-2.0943996906280518, 2.0943996906280518],
  [-3.1066997051239014, 3.1066997051239014], [-2.5306997299194336, 1.0471998453140259],
  [-3.1066997051239014, 3.1066997051239014], [-1.0471998453140259, 1.0471998453140259],
  [-1.5707999467849731, 1.5707999467849731], [0.0, 1.9199998378753662],
  [-0.42239996790885925, 1.4277000427246094], [-0.08449999243021011, 1.3291999101638794],
  [-0.26179996132850647, 1.553299903869629], [-0.15999998152256012, 1.7615998983383179],
  [-0.1745000034570694, 0.5235999226570129], [-0.0925000011920929, 1.5829998254776],
  [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982],
  [-0.3490999639034271, 0.43629997968673706], [-0.0925000011920929, 1.5829998254776],
  [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982],
  [-0.43629997968673706, 0.3490999639034271], [-0.0925000011920929, 1.5829998254776],
  [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982],
  [-0.5235999226570129, 0.1745000034570694], [-0.0925000011920929, 1.5829998254776],
  [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982]],
 [[-3.1066997051239014, 3.1066997051239014], [-2.0943996906280518, 2.0943996906280518],
  [-3.1066997051239014, 3.1066997051239014], [-2.5306997299194336, 1.0471998453140259],
  [-3.1066997051239014, 3.1066997051239014], [-1.0471998453140259, 1.0471998453140259],
  [-1.5707999467849731, 1.5707999467849731], [0.0, 1.9199998378753662],
  [-0.42239996790885925, 1.4277000427246094], [-0.08449999243021011, 1.3291999101638794],
  [-0.26179996132850647, 1.553299903869629], [-0.15999998152256012, 1.7615998983383179],
  [-0.1745000034570694, 0.5235999226570129], [-0.0925000011920929, 1.5829998254776],
  [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982],
  [-0.3490999639034271, 0.43629997968673706], [-0.0925000011920929, 1.5829998254776],
  [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982],
  [-0.43629997968673706, 0.3490999639034271], [-0.0925000011920929, 1.5829998254776],
  [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982],
  [-0.5235999226570129, 0.1745000034570694], [-0.0925000011920929, 1.5829998254776],
  [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982]]]
RATE = 480
TICKS = 885
MODELS = Path(__file__).parents[1] / "models"
SIDES = ("left", "right")
WORKTOPS = ("desk", "Table")


@lru_cache
def expected_links():
    from pxr import Usd
    s = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    return frozenset(
        p.GetName() for p in s.GetPrimAtPath("/revotron_bimanual").GetChildren()
        if p.GetAttribute("physxContactReport:threshold").Get() == 0.
    )


@lru_cache
def commands():
    from pxr import Usd
    s = Usd.Stage.Open(str(MODELS / (TASK + "_motion.usdc")))
    a = s.GetDefaultPrim().GetAttribute("jointTargetsRad")
    q = np.asarray(a.Get(), dtype=float).reshape(TICKS, 2, 28)
    q.flags.writeable = False
    return q


def limits(q, bounds, commanded=False):
    require(bounds.shape == (2, 28, 2) and np.isfinite(bounds).all()
            and np.all(bounds[..., 1] > bounds[..., 0]), "Invalid bounds")
    require(q.shape[1:] == (2, 28) and np.isfinite(q).all(), "Invalid joint samples")
    over = max(0., float((bounds[..., 0] - q).max()), float((q - bounds[..., 1]).max()))
    require(over == 0., f"Joint limit overrun {over} rad")
    if commanded:
        speed = float(np.max(abs(np.diff(q, axis=0))) * 60.)
        require(speed <= 2., f"Joint speed {speed} rad/s")
        return speed
    return over


def audit_contacts(rows, links):
    pair_depth = {}
    held = np.zeros((len(rows), len(VISIBLE), 2), bool)
    desk = np.zeros((len(rows), len(VISIBLE)), bool)
    touching = np.zeros((len(rows), len(VISIBLE), len(VISIBLE)), bool)
    count = 0
    for i, contacts in enumerate(rows):
        for a, b, kind, force, depth, *rest in contacts:
            require(len(rest) == 6 and kind in ("rigid","soft") and
                    np.isfinite([force, depth, *rest]).all(), "Invalid contact")
            key = (a, b, kind)
            pair_depth[key] = max(pair_depth.get(key, 0.), depth)
            count += 1
            if abs(force) < 1.e-6 and depth <= 0.:
                continue
            for item, other in ((a, b), (b, a)):
                if item not in VISIBLE:
                    continue
                j = VISIBLE.index(item)
                if other in links:
                    hand = int(other.startswith("right_") or other.endswith("_R"))
                    held[i, j, hand] = True
                elif other in WORKTOPS:
                    # The reported normal points toward actor 0. Retain the full
                    # pair list for verify_motion, including non-support contacts.
                    up = rest[-1] if item == a else -rest[-1]
                    desk[i, j] |= kind == "rigid" and force > 0. and force * up >= 1.e-6
                elif other in VISIBLE:
                    touching[i, j, VISIBLE.index(other)] = True
    return pair_depth, held, desk, touching, count


def verify(data):
    require(data["task"] == TASK and data["rate_hz"] == RATE and data["ticks"] == TICKS
            and tuple(data["body_order"]) == BODIES, "Wrong task, rate or bodies")
    n = TICKS * 8
    require(data["steps"] == n and len(data["contacts"]) == n
            and np.array_equal(data["step"], np.arange(1, n + 1)), "Missing 480 Hz sample")
    links = frozenset(data["robot_links"])
    require(links == expected_links() and links, "Incomplete reporting_links")
    b = np.asarray(data["bounds_rad"])
    require(np.array_equal(b, np.asarray(BOUNDS)), "Wrong RevoTron limits")
    q = np.asarray(data["command_rad"])
    require(np.array_equal(q, commands()), "Commands differ from motion layer")
    speed = limits(q, b, True)
    m = np.asarray(data["measured_rad"])
    require(len(m) == n, "Missing measured joints")
    over = limits(m, b)
    z = np.asarray(data["elbow_m"])
    require(z.shape == (n, 2) and np.isfinite(z).all() and (z > 0).all(), "Elbow evidence")
    hand = np.asarray(data["hand_xyzw"])
    require(hand.shape == (n, 2, 4), "Hand samples")
    posture = {s: verify_hand_posture(hand[:, h], s) for h,s in enumerate(SIDES)}
    pose = np.asarray(data["poses_m_xyzw"])
    require(pose.shape == (n,len(BODIES),7) and np.isfinite(pose).all() and
            np.allclose(np.linalg.norm(pose[...,3:],axis=2), 1, atol=1e-5), "Invalid body pose")
    depths, held, desk, touching, count = audit_contacts(data["contacts"], links)
    safety = verify_motion(float(z.max()), depths, links, worktops=WORKTOPS)
    safety.update(joint_overrun_480hz_rad=over, plan_speed_rad_s=speed,
                  command_overrun_rad=0., verify_hand_posture=posture,
                  reporting_links=sorted(links), samples_480hz=n, contacts=count)
    require(safety["rigid_max_mm"] == 0., "Cup rigid penetration")
    physics = measure(pose, held, desk, touching)
    return {"task": TASK, "physics_metrics": physics, "safety_metrics": safety}


@lru_cache
def walls():
    from pxr import Usd, UsdGeom
    import fcl
    model = Usd.Stage.Open(str(MODELS / (TASK + ".usdc")))
    parts = []
    for name in VISIBLE:
        mesh = model.GetPrimAtPath("/World/Objects/" + name + "/mesh_000")
        v = np.asarray(mesh.GetAttribute("points").Get(), dtype=float)
        require(np.all(np.asarray(mesh.GetAttribute("faceVertexCounts").Get()) == 3), "Cup triangles")
        f = np.asarray(mesh.GetAttribute("faceVertexIndices").Get(),dtype=np.int32).reshape(-1,3)
        x = np.asarray(UsdGeom.Xformable(mesh).GetLocalTransformation())
        v = np.ascontiguousarray(v @ x[:3,:3] + x[3,:3])
        shape = fcl.BVHModel()
        shape.beginModel(len(f), len(v))
        shape.addSubModel(v, f)
        shape.endModel()
        parts.append((v,shape))
    return parts


def wall_test(pos, rot):
    import fcl
    request = fcl.CollisionRequest(num_max_contacts=1)
    geometry = walls()
    bodies = [fcl.CollisionObject(x[1]) for x in geometry]
    for i, (p,r) in enumerate(zip(pos,rot,strict=True)):
        for j, body in enumerate(bodies):
            body.setTransform(fcl.Transform(r[j], p[j]))
        require(not fcl.collide(*bodies, request, fcl.CollisionResult()), f"Cup wall intersection at {i}")


@lru_cache
def table_top_z():
    """World height of the enabled table collision meshes in this package."""
    from pxr import Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.Open(str(MODELS / (TASK + "_physics.usdc")))
    table = stage.GetPrimAtPath("/Table")
    require(bool(table), "Missing table")
    transforms = UsdGeom.XformCache()
    tops = []
    for prim in Usd.PrimRange(table):
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or not prim.GetAttribute("physics:collisionEnabled").Get():
            continue
        require(prim.IsA(UsdGeom.Mesh), "Unexpected table collider")
        matrix = np.asarray(transforms.GetLocalToWorldTransform(prim))
        points = np.asarray(prim.GetAttribute("points").Get(), dtype=float)
        tops.append(float(np.max(points @ matrix[:3, 2] + matrix[3, 2])))
    require(tops and np.isfinite(tops).all(), "Missing table surface")
    return max(tops)


def check_support(poses, held, desk, touching, bottom):
    """A silent contact interval is valid only at the exact last supported pose."""
    top = table_top_z()
    require(bottom.shape == (2 * RATE, 2) and np.all(np.abs(bottom - top) < .002),
            "Cup off table")
    # PhysX can stop emitting contact reports for stationary bodies. A pose
    # change, a grip or contact with the other cup invalidates earlier evidence.
    alone = ~(held.any(axis=2) | touching.any(axis=2))
    moved = np.ones_like(desk)
    moved[1:] = np.any(poses[1:] != poses[:-1], axis=2)
    step = np.arange(1, len(poses)+1)[:, None]
    reset = np.maximum.accumulate(np.where(moved | ~alone, step, 0), axis=0)
    direct = desk & alone
    support = np.maximum.accumulate(np.where(direct, step, 0), axis=0)
    end = slice(-2*RATE, None)
    require((support[end] >= reset[end]).all(), "Missing continuous table support")
    return dict(table_z_m=top, bottom_z_min_m=bottom.min(axis=0).tolist(),
                bottom_z_max_m=bottom.max(axis=0).tolist(),
                last_support_step=support[-1].tolist(),
                hold_direct_support_steps=direct[end].sum(axis=0).tolist())


def measure(poses, held, desk, touching):
    pos = poses[:, :, :3]
    rot = Rotation.from_quat(poses[:,:,3:].reshape(-1,4)).as_matrix().reshape(-1,2,3,3)
    require(len(poses) >= 2*RATE, "Missing cup hold")
    outer,inner = pos.transpose(1,0,2)
    delta = outer - outer[0]
    lift = float(delta[:,2].max())
    shift = float(np.linalg.norm(delta[:,:2],axis=1).max())
    require(lift <= .020 and shift <= .020, "Outer cup moved over 20 mm")
    horizontal = np.linalg.norm((inner-outer)[:,:2],axis=1)
    outer_v,inner_v = [g[0] for g in walls()]
    # Project both meshes on the world vertical. An off-axis near miss cannot pass.
    def height(v, j, reducer):
        out = np.empty(len(pos))
        for start in range(0,len(pos),128):
            section = slice(start,start+128)
            out[section] = reducer(rot[section,j,2] @ v.T, axis=1) + pos[section,j,2]
        return out
    inner_bottom = height(inner_v,1,np.min)
    clear = inner_bottom-height(outer_v,0,np.max)
    require(clear[0] < 0 and horizontal[0] < .010 and inner[0,2] > outer[0,2], "Not nested")
    separated = np.flatnonzero((clear > 0) & (horizontal < .020))
    require(len(separated)>0, "Inner cup never cleared rim")
    first = int(separated[0])
    require(np.all(horizontal[:first]<.020), "Side extraction")
    require((held[:first+1,0,0] & held[:first+1,1,1]).any(), "Missing brace or pinch")
    end = slice(-2*RATE,None)
    require(horizontal[end].min() >= .050, "Final separation below 50 mm")
    require((rot[end,:,2,2] >= np.cos(np.deg2rad(5))).all(), "Cup not upright")
    require(not held[end].any(), "Cups still held")
    outer_bottom = pos[end,0,2] + np.min(rot[end,0,2] @ outer_v.T, axis=1)
    bottom = np.column_stack((outer_bottom, inner_bottom[end]))
    support = check_support(poses, held, desk, touching, bottom)
    spread = float(np.linalg.norm(np.ptp(pos[end],axis=0),axis=1).max())
    require(spread < .001, "Unstable cups")
    wall_test(pos,rot)
    return dict(outer_lift_mm=lift*1000, outer_shift_mm=shift*1000,
                min_final_separation_mm=float(horizontal[end].min()*1000),
                rim_clearance_mm=float(clear.max()*1000), clear_step=first+1,
                hold_s=2., hold_span_mm=spread*1000, wall_samples=len(pos), intersections=0, **support)
