"""Replay the same checks on measured 480 Hz poses and PhysX point reports."""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from .safety import require, verify_motion, verify_hand_posture

TASK = 'proposal_02_spoon_ball'
RATE = 480
BODIES = ('spoon_1', 'bowl', 'ball', 'plate_1')
MASSES = {'spoon_1': 0.03999999910593033, 'bowl': 0.23999999463558197, 'ball': 0.04592999815940857, 'plate_1': 0.3499999940395355}
SCALES = [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
PAIRS = (('spoon_1', 'bowl', 'ball'), ('spoon_1', 'bowl', 'ball'))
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
    post = {s: verify_hand_posture(hand[:, h], s, min_down=0.0) for h, s in enumerate(SIDES)}
    c = shape(data["contacts"], (len(data["contacts"]), 12), "contacts")
    require(len(c) > 0, "Missing contacts")
    idx = c[:, :4].astype(int)
    require(np.array_equal(idx, c[:, :4]) and idx.min() >= 0 and idx[:, 0].max() < n
            and idx[:, 1:3].max() < len(names) and idx[:, 3].max() <= 1
            and np.all(c[:, 4] >= 0.) and np.all((c[:, 4] > 0.) | (c[:, 5] > 0.)), "Invalid contact points")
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


def norm(x):
    return np.linalg.norm(x, axis=-1)

def body(e, name):
    return e.pose[:, BODIES.index(name)]

def at(x, p):
    return np.einsum('ni,nij->nj', x - p[:, :3], matrix(p))

def center(p):
    # The golf ball mesh origin is at its base.
    return p[:, :3] + matrix(p)[:, :, 2]*.021325

def force(e, first, second, valid=None):
    hits = pair(e, first) == e.names.index(second)
    if valid is not None:
        hits &= valid
    return np.bincount(e.i[hits], e.force[hits], minlength=e.n)

def grasp(e, objs, side=None):
    links = [j for j,name in enumerate(e.names) if j<66 and
             any(name.startswith(s+'_'+digit+'_') for s in SIDES if side is None or s==side for digit in DIGITS)]
    mask = np.logical_or.reduce([np.isin(pair(e, o), links) for o in objs])
    return np.bincount(e.i[mask], e.force[mask], minlength=e.n)

def independent(data):
    from pxr import Usd, UsdPhysics
    s = Usd.Stage.Open(str(MODELS / (TASK + '_physics.usdc')))
    require(not any(x.IsA(UsdPhysics.Joint) for x in s.Traverse()), 'Bound objects')
    require(data.get('unbound') is True, 'Bound objects')
    for x in BODIES:
        p = s.GetPrimAtPath('/Objects/' + x)
        require(p and p.HasAPI(UsdPhysics.RigidBodyAPI) and p.GetAttribute('physics:rigidBodyEnabled').Get()
                and not p.GetAttribute('physics:kinematicEnabled').Get()
                and not p.GetAttribute('physxRigidBody:disableGravity').Get()
                and p.GetAttribute('physxContactReport:threshold').Get()==0., 'Non-free body '+x)

def start(e):
    independent(e.data)
    b = body(e, 'bowl')
    p = body(e, 'plate_1')
    x = center(body(e, 'ball'))
    xb = at(x, b)
    xp = at(x, p)
    require(norm(xb[0,:2]) < .056 and .021 <= xb[0,2] < .05792, 'Ball starts outside bowl')
    require(np.any(force(e,'ball','bowl')[:RATE] > 0.), 'Missing bowl floor support')
    other = pair(e,'ball')
    require(not np.any((other >= 0) & (other < 66)), 'Hand-ball contact')
    require(not np.any(other == e.names.index('Table')), 'Ball hit table')
    return b,p,x,xb,xp

def rest(e, first):
    # The speed, angular and load checks follow tabletop.verify_book_ramp.check_rest.
    p = body(e,'plate_1')
    g = body(e,'ball')
    x = center(g)
    xp = at(x,p)
    hold = 2*RATE+1
    support = force(e,'ball','plate_1')
    hit = np.flatnonzero((np.arange(e.n)>=first) & (support>0))
    require(len(hit)>0 and hit[0]<=e.n-hold, 'No landing with 2 s remaining')
    tail = slice(-hold,None)
    landed = slice(hit[0],None)
    require(np.all(norm(xp[landed,:2])+.02151 <= .12454)
            and np.all((xp[landed,2]>=.021) & (xp[landed,2]<.048))
            and np.all(matrix(p[tail])[:,2,2]>.99), 'Ball outside plate')
    vel = shape(e.data['ball_velocity'], (e.n,6), 'ball velocity')[tail]
    drift = norm(x[tail]-x[-1]).max()*1000.
    speed = norm(vel[:,:3]).max()*1000.
    r = matrix(g[tail])
    turn = Rotation.from_matrix(r@r[-1].T).magnitude().max()
    require(np.all(support[tail]>.05)
            and np.isclose(support[tail].mean(), MASSES['ball']*9.81,rtol=.05)
            and drift<1 and speed<2 and turn<np.deg2rad(1.)
            and norm(vel[:,3:]).max()<.1, 'Ball not at rest for two seconds')
    return dict(landing_step=int(hit[0]),rest_s=(hold-1)/RATE,rest_drift_mm=float(drift),
                rest_max_mm_s=float(speed),rest_turn_deg=float(np.rad2deg(turn)),
                final_in_plate_mm=(xp[-1]*1000).tolist(),support_min_N=float(support[tail].min()))

def check(e):
    b,p,x,xb,xp = start(e)
    s = body(e,'spoon_1')
    hand = grasp(e,['spoon_1'])
    drift = norm(b[:,:3]-b[0,:3]).max()
    require(drift<=.020, 'Bowl displacement')
    hold = force(e,'ball','spoon_1')
    require(not np.any(hold[:RATE]) and norm(s[0,:2]-x[0,:2])>.10, 'Preloaded ball')
    cup = s[:,:3] + matrix(s) @ np.array([-.058,.019,.020])
    path = at(cup,b)
    # Count only contact beneath the centre, with an upward support component.
    under = (e.xyz[:,2] < x[e.i,2]) & (np.abs(e.normal[:,2])>0)
    support = force(e,'ball','spoon_1',under)
    cut = np.flatnonzero((norm(path[:,:2])<.078) & (path[:,2]<xb[:,2])
                         & (path[:,2]<.05792) & (xb[:,2]<.05792) & (support>0) & (hand>0))
    require(len(cut)>0, 'No spoon insertion below ball in bowl')
    floor = force(e,'ball','bowl')
    rim = np.flatnonzero(xb[:,2]>.05792+.021325)
    require(len(rim)>0 and rim[0]>cut[0], 'Ball never cleared rim')
    bottom = np.flatnonzero(floor[:rim[0]]>0)
    require(len(bottom)>0, 'Missing lift from bowl')
    begin = min(int(bottom[-1]+1),int(rim[0]))
    # Include the start of the lift even when the rolling ball still touches the bowl wall.
    rising = np.flatnonzero(xb[cut[0]:rim[0],2] > xb[cut[0],2]+.001)
    if len(rising):
        begin = min(begin,int(cut[0]+rising[0]))
    over = np.flatnonzero((norm(xp[:,:2])+.02151<=.12454) & (xp[:,2]>.02559))
    require(len(over)>0 and over[0]>rim[0], 'No transfer over plate')
    gaps = np.flatnonzero(support[begin:]<=0)
    require(len(gaps)>0, 'No release')
    release = int(begin+gaps[0])
    require(release>over[0] and norm(xp[release-1,:2])+.02151<=.12454, 'Spoon support interrupted')
    require(np.all(hand[begin:release]>0), 'Spoon grip interrupted')
    require(not np.any(floor[rim[0]:]>0) and not np.any(hold[release:]>0), 'Recontact after transfer')
    require(not np.any(force(e,'ball','plate_1')[:release-1]>0), 'Early plate contact')
    return dict(insertion_step=int(cut[0]),lift_step=begin,rim_step=int(rim[0]),
                over_plate_step=int(over[0]),release_step=release,
                supported_steps=release-begin,min_support_N=float(support[begin:release].min()),
                hand_ball_contacts=0,bowl_max_mm=float(1000*drift),**rest(e,release-1))
