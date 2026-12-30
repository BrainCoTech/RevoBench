"""Replay the same checks on measured 480 Hz poses and PhysX point reports."""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from .safety import require, verify_motion, verify_hand_posture

TASK = 'proposal_88_edge_plate_retrieve'
RATE = 480
BODIES = ('plate_1', 'mug_1')
MASSES = {'plate_1': 0.3499999940395355, 'mug_1': 0.25}
SCALES = [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
PAIRS = ('plate_1', 'plate_1')
SIDES = ('left', 'right')
DIGITS = ('thumb', 'index', 'middle', 'ring', 'little')

MODELS = Path(__file__).parents[1] / 'models'

def read_motion():
    from pxr import Usd
    s = Usd.Stage.Open(str(MODELS / (TASK + "_motion.usdc")))
    root = s.GetDefaultPrim()
    q = np.asarray(root.GetAttribute('jointTargetsRad').Get()).reshape(-1, 2, 28)
    labels = list(root.GetAttribute('phase').Get())
    require(len(q) == len(labels) and root.GetAttribute('rateHz').Get() == 60, "Invalid plan")
    return labels, q

@lru_cache
def expected_links():
    from pxr import Usd
    stage = Usd.Stage.Open(str(MODELS / 'tabletop_revotron_physics.usdc'))
    links = stage.GetPrimAtPath('/revotron_bimanual').GetChildren()
    return frozenset(p.GetName() for p in links if p.GetAttribute('physxContactReport:threshold').Get() == 0.)

def matrix(poses):
    return Rotation.from_quat(poses[:, 3:7]).as_matrix()

def local(points, pose):
    x = points - pose[:, None, :3]
    return np.einsum("nbi,nij->nbj", x, matrix(pose))

def shape(x, form, label):
    x = np.asarray(x)
    require(x.shape == form, "Incomplete " + label)
    if not np.isfinite(x).all():
        raise FloatingPointError("Nonfinite " + label)
    return x

def evidence(data):
    n = data["steps"]
    labels, q = read_motion()
    require(data["task"] == TASK and data["rate_hz"] == RATE and tuple(data["body_order"]) == BODIES, "Wrong trace schema")
    require(len(labels) == data["plan_ticks"] == data["ticks"] and n == 8*len(labels)
            and list(data["phase"]) == labels, "Incomplete run")
    links = frozenset(data["robot_links"])
    require(len(links) == 66 and links == expected_links(), "Incomplete robot reporting")
    names = data["actors"]
    require(names == list(data["robot_links"]) + ["Table", *BODIES], "Actor order")
    require(data["hand_frames"] == [s + "_hand_base_link" for s in SIDES]
            and data["fingertip_links"] == [s + "_" + d + "_DIP_Link" for s in SIDES for d in DIGITS], "Link order")
    for b, m in MASSES.items():
        require(np.isclose(data["masses_kg"][b], m, atol=1.e-6, rtol=0.), "Unexpected mass " + b)
    measured = shape(data["measured"], (n, 2, 28), "joints")
    cmd = shape(data["command"], (len(q), 2, 28), "commands")
    bounds = shape(data["bounds"], (2, 28, 2), "bounds")
    require(np.array_equal(cmd, q), "Motion does not match package")
    speed = float(np.max(np.abs(np.diff(q, axis=0))) * 60.)
    require(speed <= 2., "Joint speed")
    lo, hi = bounds.transpose(2, 0, 1)
    require(np.all(lo < hi) and np.all(q >= lo) and np.all(q <= hi), "Command overrun")
    over = float(max(0., (measured-hi).max(), (lo-measured).max()))
    require(over == 0., f"Measured overrun {over:.12g} rad")
    hand = shape(data["hand_xyzw"], (n, 2, 4), "palms")
    pose = shape(data["poses"], (n, len(BODIES), 7), "objects")
    tips = shape(data["fingertip_poses"], (n, 10, 7), "fingertips")
    for x in [pose, tips]:
        require(np.allclose(np.linalg.norm(x[:, :, 3:], axis=-1), 1., atol=1.e-5), "Bad pose")
    v = shape(data["velocity_m_s"], (n, 3), "velocity")
    elbow = shape(data["elbow_m"], (n, 2), "elbows")
    post = {s: verify_hand_posture(hand[:, h], s) for h, s in enumerate(SIDES)}
    c = shape(data["contacts"], (len(data["contacts"]), 12), "contacts")
    require(len(c) > 0, "Missing contacts")
    idx = c[:, :4].astype(int)
    require(np.array_equal(idx, c[:, :4]) and idx.min() >= 0 and idx[:, 0].max() < n
            and idx[:, 1:3].max() < len(names) and idx[:, 3].max() <= 1
            and np.all(c[:, 4] >= 0.) and np.all((c[:, 4] >= 1.e-6) | (c[:, 5] > 0.)), "Invalid contact points")
    tick, a, b, rubber = idx.T
    keys = ((a * len(names) + b) * 2 + rubber)
    peak = np.zeros(len(names)**2*2)
    np.maximum.at(peak, keys, c[:, 5])
    depths = {}
    for key in np.unique(keys):
        x, y = divmod(int(key)//2, len(names))
        depths[names[x], names[y], 'soft' if key % 2 else 'rigid'] = float(peak[key])
    safety = verify_motion(float(elbow.max()), depths, links, worktops=('Table', 'desk'))
    result = dict(safety=safety, posture=post, min_down=min(p["min_down"] for p in post.values()),
                  max_inward=max(p["max_inward"] for p in post.values()),
                  wrist_J5_J6_J7_deg=np.rad2deg(abs(measured[:, :, 4:7]).max(0)).tolist(),
                  command_overrun_rad=0., joint_overrun_480hz_rad=over, max_joint_speed_rad_s=speed,
                  substeps=n, contact_points=len(c))
    return SimpleNamespace(data=data, n=n, pose=pose, tips=tips, measured=measured, v=v,
                           phase=np.repeat(labels, 8), c=c, i=tick, a=a, b=b, pad=rubber.astype(bool),
                           force=c[:, 4], xyz=c[:, 6:9], normal=c[:, 9:12], names=names, report=result)

def pair(e, item):
    act = e.names.index(item)
    return np.where(e.a == act, e.b, np.where(e.b == act, e.a, -1))

def verify(data):
    e = evidence(data)
    return {**e.report, "physics": check(e)}



@lru_cache
def geometry():
    from pxr import Usd, UsdGeom
    from scipy.spatial import ConvexHull
    def world(p):
        return np.asarray(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0)).T
    def points(m, base=None):
        trans = world(m)
        if base:
            trans = np.linalg.inv(world(base)) @ trans
        vertices = np.asarray(m.GetAttribute("points").Get()) @ trans[:3,:3].T + trans[:3,3]
        return vertices[ConvexHull(vertices).vertices]
    s = Usd.Stage.Open(str(MODELS / (TASK + "_physics.usdc")))
    plate = s.GetPrimAtPath("/Objects/plate_1")
    v = points(plate.GetChild("mesh_000"), plate)
    desk = points(s.GetPrimAtPath("/Table/convex_0"))
    robot = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    pads = {}
    for finger in DIGITS[1:]:
        root = robot.GetPrimAtPath("/revotron_bimanual/right_"+finger+"_DIP_Link")
        mesh = next(p for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Mesh) and "_DIP_rubber_link/" in str(p.GetPath()))
        pads[finger] = points(mesh, root)
    return v, desk.min(0), desk.max(0), pads

def extremes(vertices, poses, axis, upper):
    rows = matrix(poses)[:, axis]
    op = np.max if upper else np.min
    parts = [op(rows[i:i+256] @ vertices.T, axis=1) for i in range(0,len(rows),256)]
    return np.concatenate(parts) + poses[:, axis]

def check(e):
    v, low, high, pads = geometry()
    edge = float(low[1])
    plate = e.pose[:,0]
    y = extremes(v, plate, 1, False)
    rim_top = extremes(v, plate, 2, True)
    xy = v @ matrix(plate)[0, :2].T + plate[0,:2]
    require((xy >= low[:2]).all() and (xy <= high[:2]).all() and y[0] >= edge, "Plate starts over edge")
    across = np.flatnonzero(y < edge)
    require(len(across), "No rim crossing")
    cross = int(across[0])
    com = plate[:,:3] + matrix(plate) @ np.asarray(e.data['com_m']['plate_1'])
    supported = ((com[:,:2] > low[:2]) & (com[:,:2] < high[:2])).all(1)
    other = pair(e, 'plate_1')
    mug = pair(e, 'mug_1')
    require(not ((mug >= 0) & ((mug < 66) | (mug == e.names.index("plate_1")))).any(), "Mug collision")
    touch = (other >= 0) & (other < 66) & (e.force > 0)
    require((touch & (e.i < cross)).any(), "Missing push")
    thumb = touch & (other == e.names.index('right_thumb_DIP_Link'))
    z_thumb = np.full(e.n, -np.inf)
    np.maximum.at(z_thumb, e.i[thumb], e.xyz[thumb,2])
    choices = []
    for fid, finger in enumerate(DIGITS[1:]):
        lower = touch & (other == e.names.index('right_'+finger+'_DIP_Link'))
        pinches = np.flatnonzero(lower & (z_thumb[e.i] > e.xyz[:, 2]))
        if len(pinches):
            at = pinches[np.argmin(e.i[pinches])]
            choices.append((int(e.i[at]), fid, finger, at))
    require(choices, "No opposed pinch")
    pinch, fid, finger, at = min(choices)
    require(cross + 1 < pinch and supported[cross:pinch+1].all() and y[pinch] < edge,
            "Unsupported plate or early pinch")
    require(e.xyz[at,1] < edge, "Pinch inside desk")
    q = e.tips[cross:pinch+1,6+fid]
    outer = extremes(pads[finger], q, 1, True)
    top = extremes(pads[finger], q, 2, True)
    top_rim = rim_top[cross:pinch+1]
    front = y[cross:pinch+1]
    outside = (outer < edge) & (outer < front) & (top < top_rim)
    entry = (outer >= front) & (front < edge) & (top < top_rim)
    out = np.flatnonzero(outside)
    require(len(out) and out[0] > 1, "No lower finger outside")
    inside = np.flatnonzero(entry & (np.arange(len(q)) > out[0]))
    require(len(inside) and cross+inside[0] < pinch and (outer[inside[0]] < edge),
            "Lower finger did not enter from outside before pinch")
    require((top[:out[0]] >= top_rim[:out[0]]).any(), "Missing outside descent")
    peak = int(np.argmax(plate[:,2]))
    require(pinch < peak and plate[peak,2] > plate[0,2] and
            (extremes(v, plate[peak:peak+1], 2, False)[0] > high[2]), "Missing lift")
    xy = v @ matrix(plate)[-1,:2].T + plate[-1,:2]
    require((xy >= low[:2]).all() and (xy <= high[:2]).all(), "Incomplete return")
    require(((other == e.names.index('Table')) & (e.i >= e.n-RATE) & (e.force > 0)).any(),
            "Plate not placed")
    require(not (touch & (e.i >= e.n-8)).any(), "Plate not released")
    return dict(table_edge_y_m=edge, initial_min_y_m=float(y[0]), min_y_m=float(y.min()),
                rim_crossing_step=cross, supported_step=cross+1, min_com_margin_m=float(com[cross:pinch+1,1].min()-edge),
                outside_step=int(cross+out[0]), lower_entry_step=int(cross+inside[0]),
                lower_finger=finger, pinch_step=pinch, peak_lift_step=peak,
                lift_mm=float((plate[peak,2]-plate[0,2])*1000), mug_contacts=0, final_min_y_m=float(y[-1]))
