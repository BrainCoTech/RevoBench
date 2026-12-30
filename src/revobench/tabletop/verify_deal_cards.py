"""Replay the same checks on measured 480 Hz poses and PhysX point reports."""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from .safety import require, verify_motion, verify_hand_posture

TASK = 'daily_tabletop_deal_playing_cards'
BODIES = ('deck', 'card_1', 'card_2', 'card_3', 'card_4', 'card_5', 'card_6', 'small_tray_1')
SCALES = [[0.8999999761581421, 1.095867395401001, 1.095867395401001], [0.8999999761581421, 1.095867395401001, 1.095867395401001], [0.8999999761581421, 1.095867395401001, 1.095867395401001], [0.8999999761581421, 1.095867395401001, 1.095867395401001], [0.8999999761581421, 1.095867395401001, 1.095867395401001], [0.8999999761581421, 1.095867395401001, 1.095867395401001], [0.8999999761581421, 1.095867395401001, 1.095867395401001], [0.5400000071525568, 0.6575204633681153, 0.6575204633681153]]
MASSES = {'deck': 0.08500000089406967, 'card_1': 0.0024999999441206455, 'card_2': 0.0024999999441206455, 'card_3': 0.0024999999441206455, 'card_4': 0.0024999999441206455, 'card_5': 0.0024999999441206455, 'card_6': 0.0024999999441206455}
RATE = 480
SIDES = ('left', 'right')
DIGITS = ('thumb', 'index', 'middle', 'ring', 'little')
PAIRS = (('deck', 'card_1', 'card_2', 'card_3', 'card_4', 'card_5', 'card_6'), ('deck', 'card_1', 'card_2', 'card_3', 'card_4', 'card_5', 'card_6'))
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


def loads(e, obj, group):
    """Sum positive normal loads, preserving the original 480 Hz time base."""
    actor = pair(e, obj)
    ids = [e.names.index(g) for g in group]
    select = np.isin(actor, ids)
    return np.bincount(e.i[select], weights=e.force[select], minlength=e.n)

def hand(e, side):
    return [link for link in e.data['robot_links'] if link.startswith(side + '_')]

def length(x):
    return np.linalg.norm(x, axis=-1)

def check(e):
    stats, checks = metrics(e)
    for reason, passed in checks.items():
        require(bool(passed), reason)
    return stats


def metrics(e):
    deck, *stack, tray = BODIES
    base, tray_pose = e.pose[:,0], e.pose[:,-1]
    cards = e.pose[:,1:7]
    deck_frame = local(cards[:,:,:3],base)
    tray_frame = local(cards[:,:,:3],tray_pose)
    # Use the oriented footprints of both rectangles. Track the same card ID before,
    # during and after departure, including any extra leave-and-return excursion.
    card_x = np.stack([matrix(cards[:,j])[:,:2,0] for j in range(6)],axis=1)
    card_y = np.stack([matrix(cards[:,j])[:,:2,1] for j in range(6)],axis=1)
    base_x,base_y = matrix(base)[:,:2,0],matrix(base)[:,:2,1]
    axes = [np.broadcast_to(v[:,None,:],card_x.shape) for v in (base_x,base_y)] + [card_x,card_y]
    def proj(axis,v):return np.abs((axis*v).sum(-1))
    gap = np.full(cards.shape[:2],-np.inf)
    for a in axes:
        u=a/np.maximum(length(a)[...,None],1.e-12)
        width=.03064738*proj(u,card_x)+.0445*proj(u,card_y)
        width+=.03369756*proj(u,axes[0])+.0465*proj(u,axes[1])
        gap=np.maximum(gap,proj(u,cards[:,:,:2]-base[:,None,:2])-width)
    # Lifting a second card clear of the deck also constitutes a departure.
    off=(gap>0.)|(deck_frame[:,:,2]>.022)
    deck_top=(deck_frame[:,:,2]>=.0144)&(deck_frame[:,:,2]<=.0174)
    near=(length(deck_frame[:,:,:2])<.026)&deck_top
    touch = np.stack([loads(e,b,e.data['robot_links']) for b in stack],axis=1)
    right = np.stack([loads(e,b,hand(e,'right')) for b in stack],axis=1)
    support = np.stack([loads(e,b,['Table']) for b in stack],axis=1)
    flat = np.stack([matrix(cards[:,j])[:,2,2] for j in range(6)],axis=1)
    tail=slice(-RATE,None)
    still=length(np.ptp(cards[tail,:,:3],axis=0))<=.001
    released=(touch[tail].max(0)==0)
    table=(np.abs(cards[tail,:,2]-.8225).max(0)<=1.e-5)&(flat[tail].min(0)>.999)&(support[tail].max(0)>0)&(gap[tail].min(0)>0.)
    final_ids=np.flatnonzero(table)
    staying=np.flatnonzero(~off.any(0))
    events=[]
    bottom=bool(staying.tolist()==[0,1,2])
    tray_ok=False
    if bottom:
        p=tray_frame[:,:3]
        extent_x=.03064738*proj(card_x[:,:3],matrix(tray_pose)[:,None,:2,0])+.0445*proj(card_y[:,:3],matrix(tray_pose)[:,None,:2,0])
        extent_y=.03064738*proj(card_x[:,:3],matrix(tray_pose)[:,None,:2,1])+.0445*proj(card_y[:,:3],matrix(tray_pose)[:,None,:2,1])
        tray_ok=bool(np.all(np.abs(p[:,:,0])+extent_x<=.084) and np.all(np.abs(p[:,:,1])+extent_y<=.0683)
                     and np.all(near[:,:3]) and still[:3].all() and released[:3].all()
                     and np.any(loads(e,stack[0],[deck])[tail]>0.))
    single=True
    for j in np.flatnonzero(off.any(0)):
        leave=int(np.flatnonzero(off[:,j])[0])
        hit=np.flatnonzero(right[:,j]>.008)
        if not len(hit) or hit[0]>leave:
            single=False
            continue
        start=int(hit[0]);stop=max(int(hit[-1]),leave)
        pressed=np.any(np.delete(touch[start:stop+1],j,axis=1)>0.)
        lower_clear=bool(near[start:stop+1,:j].all())
        stable_exit=bool(off[leave:,j].all())
        single &= not pressed and stable_exit and lower_clear
        events.append(dict(card=int(j+1),first=start,departure=leave,last=stop,
                           other_card_contact=bool(pressed),still_off=stable_exit,lower_stack_intact=lower_clear))
    events.sort(key=lambda x:x['first'])
    ids=[ev['card'] for ev in events]
    ordered=len(events)==3 and ids==[6,5,4] and all(a['last']<b['first'] for a,b in zip(events,events[1:]))
    aligned=np.all(near[0]) and np.all(np.diff(deck_frame[0,:,2])>0.)
    stats=dict(table_ids=(final_ids+1).tolist(),events=events,never_left=(staying+1).tolist(),tray_ok=tray_ok,
               released_1s=released.tolist(),stable_1s=still.tolist(),table_height_error_m=np.abs(cards[tail,:,2]-.8225).max(0).tolist(),
               final_gap_m=gap[-1].tolist(),max_cards_pressed=int(np.sum(touch>0.,axis=1).max()))
    checks={
        "Initial stack": aligned,
        "Three different cards": len(final_ids)==3 and sorted(ids)==(final_ids+1).tolist(),
        "One per event": single and ordered,
        "Three cards in tray": tray_ok,
        "Released for one second": all(still) and all(released) and e.n>=RATE and events and events[-1]['last']<e.n-RATE,
    }
    return stats, checks
