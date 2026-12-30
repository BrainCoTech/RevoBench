"""Replay the same checks on measured 480 Hz poses and PhysX point reports."""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from .safety import require, verify_motion, verify_hand_posture

TASK = 'proposal_03_pliers_nut'
RATE = 480
BODIES = ('pliers_1/fixed_side', 'pliers_1/moving_side', 'fastener_9_1', 'woodbox_1')
MASSES = {'pliers_1/fixed_side': 0.10499999672174454, 'pliers_1/moving_side': 0.10499999672174454, 'fastener_9_1': 0.04699999839067459, 'woodbox_1': 0.5299999713897705}
SCALES = [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.9999999999999999, 0.9999999999999999, 1.0], [1.0, 1.0, 1.0]]
PAIRS = (('pliers_1/fixed_side', 'pliers_1/moving_side'), ('pliers_1/fixed_side', 'pliers_1/moving_side'))
SIDES = ('left', 'right')
DIGITS = ('thumb', 'index', 'middle', 'ring', 'little')
JOINTS = ('joint_0',)
ART_PATH = '/Objects/pliers_1'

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
    post = {s: verify_hand_posture(hand[:, h], s, min_down=0.0) for h, s in enumerate(SIDES)}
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


def articulated(e, n):
    require(tuple(e.data['joints']) == JOINTS, "Wrong joint order")
    h = shape(e.data['hinge_rad'], (e.n,n), "hinges")
    dh = shape(e.data['hinge_velocity'], (e.n,n), "hinge rates")
    vel = shape(e.data['object_velocity'],(e.n,len(BODIES),6),"object velocities")
    require(all(np.isfinite(e.data['masses_kg'][b]) and e.data['masses_kg'][b]>0. for b in BODIES), "Nonphysical mass")
    return h, dh, vel

def check(e):
    h, dh, vel = articulated(e, 1)
    h = h[:, 0]
    require(h.min() >= 0. and h.max() <= np.pi/6, "Pliers joint_0 limit")
    nut, box = e.pose[:, 2], e.pose[:, 3]
    require(abs(nut[0,2] - .8225) < .001 and abs(box[0,2] - .8225) < .001, "Start on table")
    other = pair(e, BODIES[2])
    require(not np.any((other >= 0) & (other < 66)), "Hand touched nut")
    jaw = np.zeros((e.n, 2))
    handle = np.zeros((e.n, 2))
    for j, body in enumerate(BODIES[:2]):
        ix = (other == e.names.index(body)) & (e.force > 0.)
        pos = e.pose[e.i[ix], j]
        require(len(pos) > 0, "Missing jaw contact")
        pts = np.einsum('ni,nij->nj', e.xyz[ix]-pos[:,:3], matrix(pos))
        # mesh_002 / mesh_001 extend distally from the joint at x=-41.46834 mm.
        require(np.all(pts[:,0] < -.04146834), "Non-jaw nut contact")
        np.add.at(jaw[:,j], e.i[ix], e.force[ix])
        hand = pair(e, body)
        ix = (hand >= 0) & (hand < 66) & (e.force > 0.)
        np.add.at(handle[:,j], e.i[ix], e.force[ix])
    table = other == e.names.index("Table")
    seat = other == e.names.index(BODIES[3])
    table_at = np.bincount(e.i[table], minlength=e.n) > 0
    seated = np.bincount(e.i[seat & (e.force > 0.)], minlength=e.n) > 0
    # Bottom of the full nut envelope, including roll and pitch.
    corners = np.array([[.02223*np.cos(a), .02223*np.sin(a), z]
                        for a in np.arange(6)*np.pi/3 for z in (0., .0098)])
    points = nut[:,None,:3] + corners @ matrix(nut).transpose(0,2,1)
    clearance = points[:,:,2].min(1) - .8225
    support = (jaw > 0.).all(1) & (handle > 0.).all(1)
    lift = np.flatnonzero(support & (clearance >= .030))
    require(len(lift) > 0, "Jaw-only lift below 30 mm")
    old = np.flatnonzero(table_at[:lift[0]])
    require(len(old)>0, "No initial table support")
    start = old[-1]+1
    require(start < e.n and not table_at[start:].any(), "Table drag after lift")
    require(np.linalg.norm(nut[:start+1,:2]-nut[0,:2],axis=1).max() <= .0005,
            "Nut dragged before lift")
    release = int(np.flatnonzero(jaw.sum(1)>0.)[-1])+1
    require(release > lift[0] and release <= e.n-240, "Nut release")
    # The original woodbox has a 10.43 mm floor and 100.93 mm rim.
    wall = local(points, box)
    inside = (np.abs(wall[:,:,0]).max(1) < .105) & (np.abs(wall[:,:,1]).max(1) < .077)
    require(inside[release-1] and inside[-240:].all(), "Nut outside woodbox")
    arrived = np.flatnonzero(inside & (np.arange(e.n) >= lift[0]))
    require(len(arrived)>0, "No carry into box")
    stop = int(arrived[0])+1
    require(stop <= release and support[start:stop].all(), "Lost two-jaw support")
    require(not np.any(seated[:stop]), "External support during carry")
    for j in range(2):
        p = e.pose[start:stop,j]
        rel = local(nut[start:stop,None,:3],p)[:,0]
        require(np.ptp(rel, axis=0).max() < .0098, "Sustained nut slip")
    require(seated[-240:].any() and not np.any((table | (other==67) | (other==68)) & (e.i>=release)),
            "Nut still held or on table")
    require(wall[-240:,:,2].min() >= .01043-.0005 and wall[-240:,:,2].max() < .10093, "Nut not within box height")
    require(np.ptp(nut[-240:,:3],axis=0).max() <= .0005 and
            np.linalg.norm(vel[-240:,2,:3],axis=1).max() < .025 and
            np.linalg.norm(vel[-240:,2,3:],axis=1).max() < .15, "Nut not settled")
    return dict(hinge_min_max_rad=[float(h.min()),float(h.max())],
                lift_mm=float(clearance[support].max()*1000), carry_steps=[int(start),stop],
                hand_nut_contacts=0, jaw_min_N=jaw[start:stop].min(0).tolist(),
                release_step=release, in_box=True, settled=True)
