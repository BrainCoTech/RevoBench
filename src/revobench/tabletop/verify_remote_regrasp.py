"""Replay the same checks on measured 480 Hz poses and PhysX point reports."""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from .safety import require, verify_motion, verify_hand_posture

TASK = 'proposal_15_remote_regrasp'
RATE = 480
BODIES = ('remote_1', 'speaker_1')
MASSES = {'remote_1': 0.12999999523162842, 'speaker_1': 0.4000000059604645}
SCALES = [[1.0, 1.0000000000000007, 1.0000000000000009], [1.0, 1.0, 1.0]]
PAIRS = (('remote_1',), ('remote_1',))
SIDES = ('left', 'right')
DIGITS = ('thumb', 'index', 'middle', 'ring', 'little')
GEOMETRY = {'remote_1': {'low': [-0.03016110509634018, -0.09499999880790722, 0.0], 'high': [0.030161105096340197, 0.0949999988079072, 0.03568916395306588], 'center': [8.673617379884035e-18, -6.938893903907228e-18, 0.01784458197653294]}, 'speaker_1': {'low': [-0.07500000298023224, -0.03759979084134102, 0.0], 'high': [0.07500000298023221, 0.03759979084134102, 0.09239980578422546], 'center': [-1.3877787807814457e-17, 0.0, 0.04619990289211273]}}
PHYSICS_PATH = {'remote_1': '/Objects/remote_1', 'speaker_1': '/Objects/speaker_1'}
INITIAL = [[0.04, 0.46, 0.8229, 0.0, 0.0, 0.8064446042674827, 0.5913096483635825], [0.23, 0.72, 0.8229, 0.0, 0.0, 0.0, 1.0]]
HINGE = []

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
    x = np.asarray(x, dtype=float)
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
    for name in BODIES:
        require(np.isfinite(data["masses_kg"][name]) and data["masses_kg"][name] > 0, "Invalid mass")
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

def centers(poses, name):
    return poses[:, :3] + matrix(poses) @ np.asarray(GEOMETRY[name]["center"])

def projected(poses, name):
    g = GEOMETRY[name]
    half = (np.asarray(g['high']) - g['low']) / 2
    radius = abs(matrix(poses)) @ half
    center = centers(poses, name)
    return center - radius, center + radius

def side_ids(e, side):
    return np.array([j for j, name in enumerate(e.names)
                     if name.startswith(side + "_") or name.endswith("_" + side[0].upper())])

def load(e, mask):
    return np.bincount(e.i[mask], weights=e.force[mask], minlength=e.n)

def no_left(e, bodies):
    left = side_ids(e, 'left')
    events = np.logical_or.reduce([np.isin(pair(e, b), left) for b in bodies])
    value = float(load(e, events).max())
    require(value == 0. and not events.any(), 'Left contact ' + str(value))
    return value

def interval(e, label):
    ids = np.flatnonzero(e.phase == label)
    require(len(ids) and ids[-1] - ids[0] + 1 == len(ids), 'Invalid phase ' + label)
    return int(ids[0]), int(ids[-1])

def orientations(e):
    r = e.pose[:,0]
    center = centers(r, BODIES[0])
    axes = matrix(r)
    # The source asset uses local +Z for buttons and -Y for the transmitter.
    forward = -axes[:,:2,1]
    bearing = e.pose[:,1,:2] - center[:,:2]
    cos = (forward * bearing).sum(1) / np.maximum(np.linalg.norm(forward,axis=1)*np.linalg.norm(bearing,axis=1),1.e-12)
    return np.degrees(np.arccos(np.clip(axes[:,2,2],-1.,1.))), np.degrees(np.arccos(np.clip(cos,-1.,1.)))

def remote_stats(e):
    remote, speaker = BODIES
    other = pair(e, remote)
    up, aim = orientations(e)
    _, settled = interval(e,'settle')
    a, b = interval(e,'regrasp')
    p, q = interval(e,'point')
    bottom = projected(e.pose[:,0],remote)[0][:,2] - .8225
    left = np.isin(other, side_ids(e,'left'))
    right = np.isin(other, side_ids(e,'right'))
    table = other == e.names.index('Table')
    turn = slice(a,q+1)
    desk = load(e,table)
    hand = load(e,right)
    right_palm = Rotation.from_quat(np.asarray(e.data['hand_xyzw'])[:,1,:])
    obj = Rotation.from_quat(e.pose[:,0,3:])
    rel = right_palm.inv()*obj
    angle = np.degrees((rel[a].inv()*rel[q]).magnitude())
    absolute = np.degrees((obj[a].inv()*obj[q]).magnitude())
    active = np.stack([load(e,np.isin(other,[j for j,n in enumerate(e.names)
                       if n.startswith('right_'+f+'_')])) for f in DIGITS],axis=1)
    # Aggregate over each complete control period. Isolated impulses cannot
    # by themselves establish a new support set.
    loads = active[turn].reshape(-1,8,5).mean(axis=1)
    masks = (loads > .01).astype(int) @ (2**np.arange(5))
    runs = []
    for i,m in enumerate(masks):
        if i==0 or int(m)!=runs[-1]['mask']:
            runs.append(dict(start_step=a+8*i, mask=int(m), fingers=[d for j,d in enumerate(DIGITS) if m & (1<<j)], ticks=0))
        runs[-1]['ticks'] += 1
    sustained = [r for r in runs if r['ticks'] >= 2 and r['mask'] != 0]
    return dict(initial_button_deg=float(up[settled]),initial_emitter_deg=float(aim[settled]),
                initial_ok=bool((up[settled]<=15) and (aim[settled]<=10)),
                turn_steps=[a,q], point_steps=[p,q],gap_min_mm=float(1000*bottom[turn].min()),
                left_peak_N=float(load(e,left).max()), table_peak_N=float(desk[turn].max()),
                point_button_deg=float(up[p:q+1].max()), point_emitter_deg=float(aim[p:q+1].max()),
                final_button_deg=float(up[-RATE:].max()), final_emitter_deg=float(aim[-RATE:].max()),
                support_min_N=float(hand[turn].min()),supported_fraction=float((hand[turn]>0).mean()),
                relative_net_deg=float(angle),world_net_deg=float(absolute),
                finger_sets=sustained,gait_changes=max(0,len(sustained)-1),
                distinct_sets=len(set(r['mask'] for r in sustained)),
                tail_hand_N=float(hand[-RATE:].max()), settled_on_desk=bool(desk[-1]>0),
                tail_motion_mm=float(np.linalg.norm(e.pose[-RATE:,0,:3]-e.pose[-1,0,:3],axis=1).max()*1000))
def check(e):
    no_left(e,BODIES[:1])
    stats = remote_stats(e)
    require(not stats['initial_ok'], 'Initial alignment')
    a,b = stats['turn_steps']
    other = pair(e,BODIES[0])
    rows = (e.i>=a) & (e.i<=b)
    require(not (rows & (other == e.names.index('Table'))).any() and stats['table_peak_N']==0., 'Table-assisted rotation')
    require(not (rows & (other == e.names.index(BODIES[1]))).any(), 'Speaker-assisted rotation')
    require(stats['gap_min_mm']>=30., 'Remote clearance ' + str(stats['gap_min_mm']))
    require(stats['support_min_N']>0., 'Unsupported regrasp')
    require(stats['relative_net_deg']>=30., 'Insufficient in-hand rotation ' + str(stats['relative_net_deg']))
    require(stats['distinct_sets']>=2, 'No finger gait')
    require(max(stats['point_button_deg'],stats['final_button_deg'])<=15., 'Button normal')
    require(max(stats['point_emitter_deg'],stats['final_emitter_deg'])<=10., 'Emitter direction')
    require(stats['tail_hand_N']==0. and stats['settled_on_desk'] and stats['tail_motion_mm']<1., 'Remote not settled')
    return stats
