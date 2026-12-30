"""Replay the same checks on measured 480 Hz poses and PhysX point reports."""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from .safety import require, verify_motion, verify_hand_posture

TASK = 'hanzi_pen_writing'
RATE = 480
BODIES = ('pen', 'writing_board')
MASSES = {'pen': 0.017999999225139618}
SCALES = [[1.0000000000000002, 1.0, 1.0000000000000002], [1.0, 1.0, 1.0]]
KINEMATIC = ('writing_board',)
PAIRS = ('pen', 'pen')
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
    c = shape(data["contacts"], (len(data["contacts"]), 13), "contacts")
    require(len(c) > 0, "Missing contacts")
    idx = c[:, :4].astype(int)
    require(np.array_equal(idx, c[:, :4]) and idx.min() >= 0 and idx[:, 0].max() < n
            and idx[:, 1:3].max() < len(names) and idx[:, 3].max() <= 1
            and np.all(c[:, 4] >= 0.) and np.all((c[:, 4] >= 1.e-6) | (c[:, 5] > 0.)), "Invalid contact points")
    tick, a, b, rubber = idx.T
    require(np.all(np.isin(c[:, 12], [0, 1])), "Invalid collider evidence")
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


def strokes():
    from pxr import Usd
    stage = Usd.Stage.Open(str(MODELS / (TASK + "_motion.usdc")))
    root = stage.GetDefaultPrim()
    def read(name):
        return np.asarray(root.GetAttribute(name).Get())
    return (read("strokeState"), read("character"), read("strokeIndex"),
            read("targetXY").reshape(-1, 2))


def tripod(e):
    tiny = e.data.get("first_tiny_forbidden")
    require(tiny is None, f"Forbidden positive impulse below 1e-6 N {tiny}")
    other = pair(e, "pen")
    pads = ["right_" + f + "_DIP_Link" for f in ("thumb", "index", "middle")]
    ids = [e.names.index(n) for n in pads]
    robot = (other >= 0) & (other < len(e.data["robot_links"]))
    forbidden = robot & ~(e.pad & np.isin(other, ids))
    if forbidden.any():
        j = np.flatnonzero(forbidden)[0]
        raise RuntimeError(f"Non-pad pen contact at substep {e.i[j]} on {e.names[other[j]]}, "
                           f"points={int(forbidden.sum())}, force={e.force[j]:.8g} N, depth={e.c[j,5]:.8g} mm")
    active = np.zeros((e.n, 3), bool)
    for col, actor in enumerate(ids):
        use = (other == actor) & e.pad & (e.force > 0)
        active[e.i[use], col] = True
    ticks = active.reshape(-1, 8, 3).any(1)
    require(ticks.any(0).all(), "Missing tripod pad")
    return ticks, dict(checked_substeps=int(e.n), forbidden_points=0,
                       active_substeps={key: int(active[:, j].sum()) for j, key in enumerate(pads)},
                       simultaneous_substeps=int(active.all(1).sum()),
                       three_pad_ticks=int(ticks.all(1).sum()))


def check(e):
    require("first_tiny_forbidden" in e.data, "Missing contact evidence under 1e-6 N")
    require(e.n == 42256, "Incomplete 42256-step writing run")
    pad_ticks, grip_report = tripod(e)
    state, character, stroke_index, targets = strokes()
    n = len(state)
    require(n*8 == e.n and targets.shape == (n, 2) and np.isfinite(targets).all(), "Stroke plan")
    down = state == "pen_down"
    cruise = np.isin(state, ["arm_move", "pen_up_cruise"])
    final = np.asarray(e.data["phase"]) == "finale_hold"
    actual = e.pose[:, 0]
    board = e.pose[:, 1]
    require(np.max(np.abs(board[:, :3]-[.04, .44, .8245])) < 1.e-5, "Moving writing board")
    axis = matrix(actual)[:, :, 2]
    nib_center = actual[:, :3] + .079*axis
    tip = actual[:, :3] + .080*axis
    normal = matrix(board)[:, :, 2]
    gap = 1000.*(np.sum((nib_center-board[:, :3])*normal, axis=1)-.0022)
    tip_z = 1000.*(tip[:, 2]-board[:, 2])
    xy = 1000.*np.linalg.norm(tip[7::8, :2] - targets, axis=1)
    other = pair(e, "pen")
    paper = other == e.names.index("writing_board")
    nib = e.c[:, 12] == 1
    require(not np.any(nib & ~paper), "Wrong nib collider")
    # Normals point toward actor 0. Reject force at the barrel or the back of the sheet.
    hit = e.i[nib]
    sign = np.where(e.a[nib] == e.names.index("pen"), 1., -1.)
    dot = np.sum(e.normal[nib]*normal[hit], axis=1)*sign
    where = e.xyz[nib]
    require(np.all(norms_mm(where-nib_center[hit]) <= 3.5), "Off-tip load")
    require(np.all(np.abs(where[:, :2]-board[hit, :2]) <= [.118, .046]), "Outside paper")
    force = np.zeros(e.n)
    np.add.at(force, hit, np.maximum(0., dot)*e.force[nib])
    tick_force = force.reshape(n, 8).max(1)
    palm = shape(e.data["hand_xyz"], (e.n, 2, 3), "palm positions")[:, 1]
    palm_R = Rotation.from_quat(np.asarray(e.data["hand_xyzw"])[:, 1]).as_matrix()
    grip = np.einsum("nji,nj->ni", palm_R, actual[:, :3]-palm)
    tilt = np.degrees(np.arccos(np.clip(-axis[:, 2], -1, 1)))
    hand = np.isin(other, [i for i, x in enumerate(e.names) if x.startswith("right_")])
    load = np.zeros(e.n)
    np.add.at(load, e.i[hand], e.force[hand])
    held = load.reshape(n, 8).max(1) >= .15
    require(np.min(actual[:, 2]-board[:, 2]) >= .030 and
            np.max(norms_mm(grip-[.052212, .036690, .104696])) <= 75 and
            tilt.max() <= 45 and np.min(-palm_R[:, 2, 0]) > .30, "Dropped or tilted pen")
    require(held[down | cruise].mean() >= .95 and held[final].mean() >= .90, "Lost pen grip")
    edges = np.flatnonzero(np.diff(np.r_[False, down, False])).reshape(-1, 2)
    require(len(edges) == 38, "Missing strokes")
    records = []
    transfers = []
    for j, (start, end) in enumerate(edges):
        mask = slice(start, end)
        require(pad_ticks[mask].all(1).any(), f"Lost tripod on stroke {j+1}")
        sid = int(stroke_index[start])
        ci = int(character[start])
        require(np.all(stroke_index[mask] == sid) and np.all(character[mask] == ci)
                and held[mask].mean() >= .95, "Invalid stroke grip")
        f = tick_force[mask]
        require((f > .02).mean() >= .50 and np.any(f > 0), f"No nib force on stroke {j+1}")
        coverage = float(np.mean((xy[mask] <= 4.) & (f > 0)))
        require(np.mean(xy[mask] <= 4.) >= .95 and np.mean(xy[mask]) <= 3., f"Stroke path {j+1}")
        require(coverage >= .50, f"No ink coverage {j+1}")
        records.append(dict(char="强脑科技"[ci], stroke=sid, start=int(start), stop=int(end),
                            peak_N=float(f.max()), positive_ticks=int((f > 0).sum()),
                            force_gt_002_ratio=float((f > .02).mean()), contact_coverage_4mm=coverage,
                            planar_coverage_4mm=float(np.mean(xy[mask] <= 4.)), mean_xy_mm=float(xy[mask].mean())))
        if j:
            mask = np.arange(edges[j-1, 1], start)
            airborne = mask[cruise[mask]]
            require(airborne.size > 0, "Missing transfer")
            section = slice(8*airborne.min(), 8*(airborne.max()+1))
            require(gap[section].min() > 2. and not np.any(paper & (e.i >= section.start) & (e.i < section.stop)),
                    f"Pen drag before stroke {j+1}")
            transfers.append(dict(next_stroke=j+1, min_clearance_mm=float(gap[section].min()),
                                  first_step=int(section.start), end_step=int(section.stop)))
    require(len({(r['char'],r['stroke']) for r in records}) == 38, "Duplicate strokes")
    require((tick_force[down] > .02).mean() >= .85 and
            np.abs(tip_z[7::8][down]).mean() <= 3., "Intermittent writing")
    for ci in range(4):
        take = down & (character == ci)
        require(take.any() and (tick_force[take] > .02).mean() >= .80 and xy[take].mean() <= 3.5, "Character")
    air = np.repeat(cruise, 8)
    require(not np.any(paper & air[e.i]) and np.min(gap[air]) > 2. and
            tip_z[air].mean() >= 8 and (tip_z[air]>=8).mean() >= .85, "Airborne pen")
    require(tip_z[7::8][final].mean() >= 30 and not np.any(paper & np.repeat(final,8)[e.i]), "Final lift")
    return dict(tripod=grip_report, strokes=records, transfers=transfers, count=len(records),
                planar_mean_mm=float(xy[down].mean()), min_air_gap_mm=float(np.min(gap[air])),
                contact_ratio=float((tick_force[down] > .02).mean()), grip_ratio=float(held[down].mean()))


def norms_mm(v):
    return np.linalg.norm(v, axis=1)*1000.
