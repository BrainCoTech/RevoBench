"""Replay the same checks on measured 480 Hz poses and PhysX point reports."""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from .safety import require, verify_motion, verify_hand_posture

TASK = 'operate_scissors'
RATE = 480
BODIES = ('Right_cut_handle_6', 'Left_scissor_handle_3', 'body_19')
MASSES = {}
SCALES = [[1.2000000476837158, 1.2000000476837158, 1.2000000476837158], [1.2000000476837158, 1.2000000476837158, 1.2000000476837158], [1.2000000476837158, 1.2000000476837158, 1.2000000476837158]]
PAIRS = (('Right_cut_handle_6', 'Left_scissor_handle_3'), ('Right_cut_handle_6', 'Left_scissor_handle_3'))
SIDES = ('left', 'right')
DIGITS = ('thumb', 'index', 'middle', 'ring', 'little')
GEOMETRY = {'Right_cut_handle_6': {'low': [-0.011441227875798043, -0.12429565163103093, -0.0057932573534141985], 'high': [0.06375521226125305, 0.10506766557962348, 0.006086858434133133], 'center': [0.026156992192727505, -0.009613993025703725, 0.00014680054035946712]}, 'Left_scissor_handle_3': {'low': [-0.03278759007380007, -0.15393271237881573, -0.005793278701608563], 'high': [0.02603386841738402, 0.10500038683415973, 0.006086843909923635], 'center': [-0.0033768608282080236, -0.024466162772328, 0.00014678260415753631]}, 'body_19': {'low': [-0.006202903636411961, -0.006202901401237693, -0.004493763383230087], 'high': [0.006202897489682724, 0.006220083744628568, 0.003440520962276236], 'center': [-3.0733646187892927e-09, 8.591171695437883e-06, -0.0005266212104769255]}}
PHYSICS_PATH = {'Right_cut_handle_6': '/Objects/object_0_scissors/Right_cut_handle_6', 'Left_scissor_handle_3': '/Objects/object_0_scissors/Left_scissor_handle_3', 'body_19': '/Objects/object_0_scissors/body_19'}
INITIAL = [[-0.01548381058064249, 0.6244325244022658, 0.830293286660676, -8.74227764301796e-08, -8.74227764301796e-08, -7.642741838761221e-15, 0.9999999999999923], [-0.015483811555683976, 0.6244325244022658, 0.830293286660676, -8.74227764301796e-08, -8.74227764301796e-08, -7.642741838761221e-15, 0.9999999999999923], [-0.015483810580643822, 0.6244325244022658, 0.830293286660676, 0.0, -8.742277643017993e-08, 0.0, 0.9999999999999962]]
HINGE = [['Right_cut_handle_6', 0.0, 20.0], ['Left_scissor_handle_3', -20.0, 0.0]]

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

def angle_deg(poses):
    # Both original joint axes point in +Z. Their rest frames agree at zero.
    rel = matrix(poses[:, 1]).transpose(0,2,1) @ matrix(poses[:, 0])
    return np.degrees(np.arctan2(rel[:, 1, 0], rel[:, 0, 0]))

def check(e):
    left = no_left(e, BODIES)
    width = sum(hi - lo for _, lo, hi in HINGE)
    require(width == 40., 'Changed joint range')
    a = angle_deg(e.pose)
    _, start = interval(e, 'settle')
    require(abs(a[start]) <= .1*width, 'Scissors not closed at start')
    peak = int(np.argmax(a))
    require(peak > start and peak < e.n - RATE and a[peak] >= .75*width, 'Insufficient opening')
    closed = np.flatnonzero((np.arange(e.n) > peak) & (abs(a) <= .10*width))
    require(len(closed) and np.max(abs(a[-RATE:])) <= .10*width, 'No closed tail')
    sides = [pair(e, b) for b in BODIES]
    hand = np.isin(sides, side_ids(e, 'right')).any(axis=0)
    require(not hand[e.i >= e.n - RATE].any(), 'Scissors not released')
    ondesk = np.array(sides) == e.names.index('Table')
    require(load(e, ondesk.any(axis=0))[-RATE:].min() > 0., 'Scissors off table')
    center = e.pose[:,2,:3]
    drift = float(np.linalg.norm(center[-RATE:] - center[-1], axis=1).max())
    require(drift <= .005, 'Center drift ' + str(drift))
    require(np.max(np.abs(center[-RATE:,2] - .8283)) <= .005, 'Scissors off table')
    force, torque = [], []
    for j, digit in enumerate(['thumb','middle']):
        key = e.names.index('right_' + digit + '_DIP_Link')
        mask = (sides[j] == key) & (e.force > 0)
        # Only accept points on the loop/handle side of each passive hinge.
        pos = e.pose[e.i[mask], j]
        handle = local(e.xyz[mask, None, :], pos)[:,0,1] < 0
        rows = np.flatnonzero(mask)[handle]
        ii = e.i[rows]
        direction = np.where(e.a[rows] == e.names.index(BODIES[j]), 1., -1.)
        lever = e.xyz[rows] - center[ii]
        axis = matrix(e.pose[ii,2])[:,:,2]
        normal_moment = (np.cross(lever, e.normal[rows])*axis).sum(axis=1)
        force.append(np.bincount(ii, weights=e.force[rows], minlength=e.n))
        torque.append(np.bincount(ii, weights=e.force[rows]*direction*normal_moment, minlength=e.n))
    paired = np.min(force,axis=0) > 0.
    counts, drive = {}, {}
    for label,sign in [('open', 1.), ('close', -1.)]:
        seg = (e.phase == label) & ((np.arange(e.n) < peak) if label=='open' else (np.arange(e.n) > peak))
        driven = seg & paired & (sign*np.gradient(a) > 0.)
        counts[label] = int(driven.sum())
        drive[label] = [int(np.count_nonzero(driven & (sign * side * tau > 0.)))
                        for tau,side in zip(torque,[1.,-1.])]
        require(counts[label] > 0 and min(drive[label]) > 0, 'No paired drive ' + label)
    return dict(range_deg=width, initial_deg=float(a[start]), peak_deg=float(a[peak]), open_fraction=float(a[peak]/width),
                peak_step=peak, closed_step=int(closed[0]), final_deg=float(a[-1]),
                tail_max_fraction=float(abs(a[-RATE:]).max()/width), center_drift_mm=1000*drift,
                left_peak_N=left, paired_steps=counts, thumb_middle_driving_steps=drive,
                released=True, tail_steps=RATE, ordered_cycles_at_least=1)
