"""Replay the same checks on measured 480 Hz poses and PhysX point reports."""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from .safety import require, verify_motion, verify_hand_posture

TASK = 'proposal_68_invert_bowl_plate'
RATE = 480
BODIES = ('bowl', 'plate_1', 'ball')
MASSES = {'bowl': 0.23999999463558197, 'plate_1': 0.3499999940395355, 'ball': 0.04592999815940857}
SCALES = [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
PAIRS = (('bowl', 'plate_1'), ('bowl', 'plate_1'))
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
    up = matrix(b)[:,:,2]
    other = matrix(p)[:,:,2]
    bp = force(e,'bowl','plate_1')
    grip = np.column_stack([grasp(e,['bowl','plate_1'],s) for s in SIDES])
    plate_hand = grasp(e,['plate_1'])
    require(norm(p[0,:2]-b[0,:2])>.210 and not np.any(bp[:RATE]), 'Already covered')
    delta = at(p[:,:3],b)
    opposed = (up*other).sum(1) < -.98
    aligned = (norm(delta[:,:2])+.085<=.12454) & opposed
    covered = np.flatnonzero(aligned & (bp>0) & (up[:,2]>.99) & (delta[:,2]>.057))
    require(len(covered)>0, 'No initial cover')
    cover = int(covered[0])
    require(np.any((plate_hand[:cover]>0) & (p[:cover,2]>b[:cover,2]+.058)), 'No plate lift')
    require(np.all(norm(xb[:cover,:2])<.078), 'Ball escaped before cover')
    table = force(e,'plate_1','Table')
    landed = np.flatnonzero((up[:,2]<-.99) & (other[:,2]>.99) & (table>0) & (bp>0))
    require(len(landed)>0 and landed[0]>cover,'Missing inverted landing')
    end = int(landed[0])
    # Use the physical takeoff and landing, never just the label of the commanded turn.
    floor = force(e,'bowl','Table')
    desk = np.flatnonzero(floor[cover:end]>0)
    require(len(desk)>0, 'Bowl never supported')
    begin = int(cover+desk[-1]+1)
    seg = slice(begin,end+1)
    require(begin<end and up[begin,2]>.99 and up[seg,2].min()<-.99
            and np.any(np.abs(up[seg,2])<.05),'Incomplete inversion')
    require(np.all(bp[seg]>0),'Lost bowl-plate force')
    require(np.all(grip[seg,0]>0),'Lost left grip')
    require(np.all(grip[seg,1]>0),'Lost right grip')
    require(np.all(aligned[seg]),'Separated cover')
    # The ball centre stays between the two closed faces and inside their shared rim.
    inside = ((xb[:,2]>=.020) & (xp[:,2]>=.020)
              & (norm(xb[:,:2])<=.078) & (norm(xp[:,:2])+.02151<=.12454))
    require(np.all(inside[cover:end+1]), 'Ball escaped during turn')
    last = np.flatnonzero(bp>0)[-1]
    tail = slice(-(2*RATE+1),None)
    require(last>=end and last<e.n-2*RATE-1 and np.all(table[tail]>0)
            and np.any(grasp(e,['bowl'])[end:]>0)
            and np.all(norm(b[tail,:2]-x[tail,:2])>.085+.02151)
            and not np.any(force(e,'ball','bowl')[tail]>0), 'Bowl not removed')
    return dict(cover_step=cover,turn_begin=begin,turn_end=end,removed_after=int(last),
                bowl_turn_deg=float(np.degrees(np.arccos(np.clip(up[begin]@up[end],-1,1)))),
                pair_min_N=float(bp[seg].min()),grip_min_N=grip[seg].min(0).tolist(),
                escape_steps=0,unbound=True,**rest(e,end))
