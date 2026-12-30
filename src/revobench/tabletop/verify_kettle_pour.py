"""Replay the same checks on measured 480 Hz poses and PhysX point reports."""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from .safety import require, verify_motion, verify_hand_posture

TASK = 'kettle_pour'
RATE = 480
BODIES = ('kettle', 'cup', 'Grain0', 'Grain1', 'Grain2', 'Grain3', 'Grain4', 'Grain5', 'Grain6', 'Grain7', 'Grain8', 'Grain9', 'Grain10', 'Grain11', 'Grain12', 'Grain13', 'Grain14', 'Grain15', 'Grain16', 'Grain17', 'Grain18', 'Grain19', 'Grain20', 'Grain21', 'Grain22', 'Grain23', 'Grain24', 'Grain25', 'Grain26', 'Grain27', 'Grain28', 'Grain29', 'Grain30', 'Grain31', 'Grain32', 'Grain33', 'Grain34', 'Grain35')
MASSES = {'kettle': 0.5, 'cup': 1.0, 'Grain0': 0.0001500000071246177, 'Grain1': 0.0001500000071246177, 'Grain2': 0.0001500000071246177, 'Grain3': 0.0001500000071246177, 'Grain4': 0.0001500000071246177, 'Grain5': 0.0001500000071246177, 'Grain6': 0.0001500000071246177, 'Grain7': 0.0001500000071246177, 'Grain8': 0.0001500000071246177, 'Grain9': 0.0001500000071246177, 'Grain10': 0.0001500000071246177, 'Grain11': 0.0001500000071246177, 'Grain12': 0.0001500000071246177, 'Grain13': 0.0001500000071246177, 'Grain14': 0.0001500000071246177, 'Grain15': 0.0001500000071246177, 'Grain16': 0.0001500000071246177, 'Grain17': 0.0001500000071246177, 'Grain18': 0.0001500000071246177, 'Grain19': 0.0001500000071246177, 'Grain20': 0.0001500000071246177, 'Grain21': 0.0001500000071246177, 'Grain22': 0.0001500000071246177, 'Grain23': 0.0001500000071246177, 'Grain24': 0.0001500000071246177, 'Grain25': 0.0001500000071246177, 'Grain26': 0.0001500000071246177, 'Grain27': 0.0001500000071246177, 'Grain28': 0.0001500000071246177, 'Grain29': 0.0001500000071246177, 'Grain30': 0.0001500000071246177, 'Grain31': 0.0001500000071246177, 'Grain32': 0.0001500000071246177, 'Grain33': 0.0001500000071246177, 'Grain34': 0.0001500000071246177, 'Grain35': 0.0001500000071246177}
SCALES = [[0.9999999503544389, 0.9999999503544389, 0.9999999999999999], [0.9999999999999045, 0.9999999999999409, 0.9999999999998453], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
PAIRS = (('kettle', 'cup'), ('kettle', 'cup'))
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



def granular_path(poses):
    # Fixed grain identities and the v6 kettle cavity and spout dimensions, in metres.
    start = np.array([0., -.077, .059])
    end = np.array([0., -.146, .120])
    length = np.linalg.norm(end - start)
    axis = (end - start)/length
    points = poses[:, 2:, :3]
    x = local(points, poses[:, 0])
    z = x[:, :, 2]
    r = np.linalg.norm(x[:, :, :2]-[.002, 0], axis=-1)
    fill = np.interp(z[0], [.004,.012,.03,.05,.065,.08,.10,.116],
                     [.067,.083,.096,.096,.089,.079,.064,.057])-.0065
    initial = (r[0] < fill) & (z[0] > .008) & (z[0] < .112)
    require(len(initial) == 36 and initial.all(), "Invalid initial fill")
    distance = (x - start) @ axis
    radius = np.linalg.norm(x-start-distance[:, :, None]*axis, axis=-1)
    entered = (distance > 0.) & (distance < length) & (radius < .017)
    cross = ((distance[:-1] < length) & (distance[1:] >= length) & (radius[1:] < .009)
             & np.logical_or.accumulate(entered[:-1], axis=0))
    exited = np.logical_or.accumulate(cross, axis=0)
    limit = np.interp(z, [.002,.012,.03,.05,.065,.08,.10,.118],
                     [.068,.084,.097,.097,.09,.08,.065,.059])
    cavity = (z >= -.001) & (z <= .121) & (r < limit)
    tube = (distance >= -.015) & (distance <= length+.006) & (radius < np.interp(distance,[0,length],[.020,.0095]))
    leaked = (~cavity[1:] & ~tube[1:] & ~exited).any(0)
    cup = local(points[-2*RATE:], poses[-2*RATE:, 1])
    inside = ((cup[:, :, 2] > .004) & (cup[:, :, 2] < .089)
              & (np.linalg.norm(cup[:, :, :2]-[.0015,0.], axis=-1) < .025)).all(0)
    good = initial & exited[-1] & ~leaked & inside
    return dict(grains=len(initial), valid_delivered=int(good.sum()), grain_ids=np.flatnonzero(good).tolist(),
                through_spout=int(exited[-1].sum()), leaked=int(leaked.sum()), stable_in_cup=int(inside.sum()),
                first_exit_steps={str(j): int(np.argmax(cross[:, j])+1) for j in np.flatnonzero(exited[-1])})

def check(e):
    kettle = e.pose[:, 0]
    height = kettle[:, 2]-kettle[0, 2]
    other = pair(e, 'kettle')
    robot = (other >= 0) & (other < len(e.data['robot_links']))
    right = np.array([v.startswith("right_") for v in e.names])[other]
    thumb = np.array([v.startswith("right_thumb_") for v in e.names])[other]
    fingers = np.array([v.startswith(tuple("right_"+d+"_" for d in DIGITS[1:])) for v in e.names])[other]
    # Use the measured point in the moving kettle frame, not the phase label.
    p = np.einsum('ni,nij->nj', e.xyz-kettle[e.i, :3], matrix(kettle)[e.i])
    bar = (abs(p[:,0]) < .025) & (abs(p[:,1]) < .083) & (p[:,2] > .18) & (p[:,2] < .224)
    def support(mask):
        return np.bincount(e.i[mask], weights=e.force[mask], minlength=e.n)
    on_bar = robot & right & bar
    grasp = (support(on_bar & thumb) > 0) & (support(on_bar & fingers) > 0) & (support(on_bar) > .5)
    require(((height > .075) & grasp).any(), "No loaded top bar lift")
    pouring = (e.phase == 'tilt_and_pour') & (height > .075)
    require(pouring.any() and grasp[7::8][pouring[7::8]].all(), "Lost top bar grip")
    result = granular_path(e.pose)
    require(result["valid_delivered"] >= result["grains"]//2, f"Spout delivery {result}")
    upright = float(matrix(kettle)[-1, 2, 2])
    require(upright > .98 and abs(height[-1]) < .015, "Kettle replacement")
    force = support(robot)
    require(e.n >= 2*RATE and force[-2*RATE:].max() < .05, "Kettle release")
    settled = kettle[-2*RATE:]
    drift = np.linalg.norm(settled[:, :3]-settled[0, :3], axis=1).max()
    rot = Rotation.from_quat(settled[:, 3:])
    turn = (rot * rot[0].inv()).magnitude().max()
    require(drift < .003 and turn < .04, "Kettle unstable")
    require(((other == e.names.index('Table')) & (e.i >= e.n-2*RATE) & (e.force > 0)).any(),
            "Kettle did not return to table")
    return dict(**result, max_lift_mm=float(height.max()*1000), height_error_mm=float(abs(height[-1])*1000),
                upright_cos=upright, top_bar_ticks=int(grasp[7::8].sum()), max_right_N=float(support(on_bar).max()),
                settled_steps=2*RATE, drift_mm=float(drift*1000), drift_rad=float(turn), final_hand_force=float(force[-1]))
