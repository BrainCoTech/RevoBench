"""Replay the same checks on measured 480 Hz poses and PhysX point reports."""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from .safety import require, verify_motion, verify_hand_posture

TASK = 'proposal_33_battery_gap'
RATE = 480
BODIES = ('battery_1', 'tea_1', 'coffee_1')
MASSES = {'battery_1': 0.023000000044703484, 'tea_1': 0.3199999928474426, 'coffee_1': 0.30000001192092896}
SCALES = [[0.9999999999999999, 0.9999999999999999, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
PAIRS = (('battery_1', 'tea_1', 'coffee_1'), ('battery_1', 'tea_1', 'coffee_1'))
SIDES = ('left', 'right')
DIGITS = ('thumb', 'index', 'middle', 'ring', 'little')
GEOMETRY = {'battery_1': {'low': [-0.025000000372529002, -0.009415849111974243, 0.0], 'high': [0.025000000372528985, 0.009415849111974243, 0.018555032089352608], 'center': [-8.673617379884035e-18, 0.0, 0.009277516044676304]}, 'tea_1': {'low': [-0.06997733563184738, -0.07000000029802322, 0.0], 'high': [0.06997733563184738, 0.07000000029802322, 0.13588614761829376], 'center': [0.0, 0.0, 0.06794307380914688]}, 'coffee_1': {'low': [-0.048901643604040146, -0.05530756339430809, 0.0], 'high': [0.04890164360404016, 0.05530756339430809, 0.1599999964237213], 'center': [6.938893903907228e-18, 0.0, 0.07999999821186066]}}
PHYSICS_PATH = {'battery_1': '/Objects/battery_1', 'tea_1': '/Objects/tea_1', 'coffee_1': '/Objects/coffee_1'}
INITIAL = [[0.004000000000000001, 0.6, 0.8229, 0.0, 0.0, 0.7071067932881645, 0.7071067690849304], [-0.09, 0.6, 0.8229, 0.0, 0.0, 0.0, 1.0], [0.079, 0.6, 0.8229, 0.0, 0.0, 0.0, 1.0]]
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

def check(e):
    battery, tea, coffee = BODIES
    _, settled = interval(e, 'settle')
    grip = interval(e, 'pinch')[0]
    lift, peak = interval(e, 'lift')
    seat = interval(e, 'seat')[1]
    rest = interval(e, 'rest')[0]
    left = no_left(e, BODIES)
    centers_m = [centers(e.pose[:, j], name) for j, name in enumerate(BODIES)]
    bat = centers_m[0]
    target = bat[settled] + [0., -.160, 0.]
    errors = np.linalg.norm(bat - target, axis=1)
    moves = {name: float(np.linalg.norm(c - c[settled], axis=1).max()) for name,c in zip(BODIES[1:], centers_m[1:])}
    require(max(moves.values()) <= .010, 'Neighbor displacement ' + str(moves))
    require(float(errors[-1]) <= .010, 'Battery target error ' + str(errors[-1]))
    top_y = projected(e.pose[:, 0], battery)[1][:, 1]
    front_y = np.minimum(*(projected(e.pose[:, j], name)[0][:, 1] for j, name in enumerate(BODIES[1:], 1)))
    margin = front_y - top_y
    require(margin[settled] < 0 and margin[rest:].min() > 0, 'Battery still in gap')
    other = pair(e, battery)
    on_desk = load(e, other == e.names.index('Table'))
    require(on_desk[settled] > 0 and on_desk[-1] > 0 and
            np.allclose(bat[-RATE//2:], bat[-1], atol=.001, rtol=0.), 'Battery not settled')
    support = np.isin(other, side_ids(e, 'right'))
    require(not support[e.i >= rest].any(), 'Battery not released')
    active = (e.i >= grip) & (e.i <= seat) & support & (e.force > 0)
    fingers = [e.names.index('right_' + f + '_DIP_Link') for f in ('thumb', 'index')]
    require(np.all(e.pad[active]) and np.isin(other[active], fingers).all(), 'Non-pad grip')
    pads = np.stack([load(e, (other == j) & e.pad) for j in fingers], axis=1)
    draw = e.phase == 'draw'
    require((pads[draw, 1] > 0.).any(), 'No index pad at draw')
    airborne = (on_desk == 0.) & (np.arange(e.n) >= lift) & (np.arange(e.n) <= seat)
    require(airborne[peak] and bat[peak, 2] > bat[settled, 2] and
            (pads[peak] > 0.).all() and (pads[airborne].min(axis=1) > 0.).any(), 'No two-pad lift')
    pinch = active & (e.i == peak) & e.pad
    points = [e.xyz[pinch & (other == j)].mean(0) for j in fingers]
    require((points[0] - bat[peak]) @ (points[1] - bat[peak]) < 0., 'No opposing pad contacts')
    return dict(initial_settled_world_m=bat[settled].tolist(), target_world_m=target.tolist(),
                settled_step=settled, final_world_m=bat[-1].tolist(), error_mm=float(1000*errors[-1]),
                neighbor_max_mm={k:v*1000 for k,v in moves.items()}, final_clearance_mm=float(1000*margin[-1]),
                lift_mm=float(1000*(bat[peak,2]-bat[settled,2])), left_peak_N=left,
                paired_pad_steps=int(np.count_nonzero(airborne & (pads > 0).all(axis=1))),
                peak_step=peak, peak_thumb_index_N=pads[peak].tolist(), nonpad_load_points=0)
