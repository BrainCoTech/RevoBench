"""Replay the entire measured trajectory, including settling and release, at 480 Hz."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from .safety import require, verify_hand_posture, verify_motion

TASK = 'solve_hanoi'
BODIES = ('base', 'large', 'medium', 'small')
VISIBLE = ('base', 'large', 'medium', 'small')
SCALES = (0.9999999999999999, 0.9999999999999999, 0.9999999999999999, 0.9999999999999999)
BOUNDS = [[[-3.1066997051239014, 3.1066997051239014], [-2.0943996906280518, 2.0943996906280518],
  [-3.1066997051239014, 3.1066997051239014], [-2.5306997299194336, 1.0471998453140259],
  [-3.1066997051239014, 3.1066997051239014], [-1.0471998453140259, 1.0471998453140259],
  [-1.5707999467849731, 1.5707999467849731], [0.0, 1.9199998378753662],
  [-0.42239996790885925, 1.4277000427246094], [-0.08449999243021011, 1.3291999101638794],
  [-0.26179996132850647, 1.553299903869629], [-0.15999998152256012, 1.7615998983383179],
  [-0.1745000034570694, 0.5235999226570129], [-0.0925000011920929, 1.5829998254776],
  [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982],
  [-0.3490999639034271, 0.43629997968673706], [-0.0925000011920929, 1.5829998254776],
  [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982],
  [-0.43629997968673706, 0.3490999639034271], [-0.0925000011920929, 1.5829998254776],
  [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982],
  [-0.5235999226570129, 0.1745000034570694], [-0.0925000011920929, 1.5829998254776],
  [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982]],
 [[-3.1066997051239014, 3.1066997051239014], [-2.0943996906280518, 2.0943996906280518],
  [-3.1066997051239014, 3.1066997051239014], [-2.5306997299194336, 1.0471998453140259],
  [-3.1066997051239014, 3.1066997051239014], [-1.0471998453140259, 1.0471998453140259],
  [-1.5707999467849731, 1.5707999467849731], [0.0, 1.9199998378753662],
  [-0.42239996790885925, 1.4277000427246094], [-0.08449999243021011, 1.3291999101638794],
  [-0.26179996132850647, 1.553299903869629], [-0.15999998152256012, 1.7615998983383179],
  [-0.1745000034570694, 0.5235999226570129], [-0.0925000011920929, 1.5829998254776],
  [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982],
  [-0.3490999639034271, 0.43629997968673706], [-0.0925000011920929, 1.5829998254776],
  [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982],
  [-0.43629997968673706, 0.3490999639034271], [-0.0925000011920929, 1.5829998254776],
  [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982],
  [-0.5235999226570129, 0.1745000034570694], [-0.0925000011920929, 1.5829998254776],
  [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982]]]
RATE = 480
TICKS = 8417
MODELS = Path(__file__).parents[1] / "models"
SIDES = ("left", "right")
WORKTOPS = ("desk", "Table")


@lru_cache
def expected_links():
    from pxr import Usd
    s = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    return frozenset(
        p.GetName() for p in s.GetPrimAtPath("/revotron_bimanual").GetChildren()
        if p.GetAttribute("physxContactReport:threshold").Get() == 0.
    )


@lru_cache
def commands():
    from pxr import Usd
    s = Usd.Stage.Open(str(MODELS / (TASK + "_motion.usdc")))
    a = s.GetDefaultPrim().GetAttribute("jointTargetsRad")
    q = np.asarray(a.Get(), dtype=float).reshape(TICKS, 2, 28)
    q.flags.writeable = False
    return q


def limits(q, bounds, commanded=False):
    require(bounds.shape == (2, 28, 2) and np.isfinite(bounds).all()
            and np.all(bounds[..., 1] > bounds[..., 0]), "Invalid bounds")
    require(q.shape[1:] == (2, 28) and np.isfinite(q).all(), "Invalid joint samples")
    over = max(0., float((bounds[..., 0] - q).max()), float((q - bounds[..., 1]).max()))
    require(over == 0., f"Joint limit overrun {over} rad")
    if commanded:
        speed = float(np.max(abs(np.diff(q, axis=0))) * 60.)
        require(speed <= 2., f"Joint speed {speed} rad/s")
        return speed
    return over


def audit_contacts(rows, links):
    pair_depth = {}
    held = np.zeros((len(rows), len(VISIBLE), 2), bool)
    desk = np.zeros((len(rows), len(VISIBLE)), bool)
    touching = np.zeros((len(rows), len(VISIBLE), len(VISIBLE)), bool)
    count = 0
    for i, contacts in enumerate(rows):
        for a, b, kind, force, depth, *rest in contacts:
            require(len(rest) == 6 and kind in ("rigid","soft") and
                    np.isfinite([force, depth, *rest]).all(), "Invalid contact")
            key = (a, b, kind)
            pair_depth[key] = max(pair_depth.get(key, 0.), depth)
            count += 1
            if abs(force) < 1.e-6 and depth <= 0.:
                continue
            for item, other in ((a, b), (b, a)):
                if item not in VISIBLE:
                    continue
                j = VISIBLE.index(item)
                if other in links:
                    hand = int(other.startswith("right_") or other.endswith("_R"))
                    held[i, j, hand] = True
                elif other in WORKTOPS:
                    # The reported normal points toward actor 0. Retain the full
                    # pair list for verify_motion, including non-support contacts.
                    up = rest[-1] if item == a else -rest[-1]
                    desk[i, j] |= kind == "rigid" and force > 0. and force * up >= 1.e-6
                elif other in VISIBLE:
                    touching[i, j, VISIBLE.index(other)] = True
    return pair_depth, held, desk, touching, count


def verify(data):
    require(data["task"] == TASK and data["rate_hz"] == RATE and data["ticks"] == TICKS
            and tuple(data["body_order"]) == BODIES, "Wrong task, rate or bodies")
    n = TICKS * 8
    require(data["steps"] == n and len(data["contacts"]) == n
            and np.array_equal(data["step"], np.arange(1, n + 1)), "Missing 480 Hz sample")
    links = frozenset(data["robot_links"])
    require(links == expected_links() and links, "Incomplete reporting_links")
    b = np.asarray(data["bounds_rad"])
    require(np.array_equal(b, np.asarray(BOUNDS)), "Wrong RevoTron limits")
    q = np.asarray(data["command_rad"])
    require(np.array_equal(q, commands()), "Commands differ from motion layer")
    speed = limits(q, b, True)
    m = np.asarray(data["measured_rad"])
    require(len(m) == n, "Missing measured joints")
    over = limits(m, b)
    z = np.asarray(data["elbow_m"])
    require(z.shape == (n, 2) and np.isfinite(z).all() and (z > 0).all(), "Elbow evidence")
    hand = np.asarray(data["hand_xyzw"])
    require(hand.shape == (n, 2, 4), "Hand samples")
    posture = {s: verify_hand_posture(hand[:, h], s) for h,s in enumerate(SIDES)}
    pose = np.asarray(data["poses_m_xyzw"])
    require(pose.shape == (n,len(BODIES),7) and np.isfinite(pose).all() and
            np.allclose(np.linalg.norm(pose[...,3:],axis=2), 1, atol=1e-5), "Invalid body pose")
    depths, held, desk, touching, count = audit_contacts(data["contacts"], links)
    safety = verify_motion(float(z.max()), depths, links, worktops=WORKTOPS)
    safety.update(joint_overrun_480hz_rad=over, plan_speed_rad_s=speed,
                  command_overrun_rad=0., verify_hand_posture=posture,
                  reporting_links=sorted(links), samples_480hz=n, contacts=count)

    physics = measure(pose, held, desk, touching)
    return {"task": TASK, "physics_metrics": physics, "safety_metrics": safety}


# Metres, from the base and ring collision primitives in solve_hanoi_physics.usdc.
POSTS = np.array([[0.,.208,0.], [0.,0.,0.], [0.,-.208,0.]])
POST_TOP = .216
DECK = .036
HEIGHT = .0495
HALF = HEIGHT / 2.
HOLE = .01748
PIN = .008
RINGS = ("large","medium","small")


def audit_moves(pos, offsets, contact, held):
    """A stack changes only on a measured departure or a measured seated arrival."""
    stacks = [[0,1,2], [], []]
    active = None
    moves = []
    expected = DECK + HALF + np.arange(3)*HEIGHT
    require((offsets[0,:,0] <= HOLE-PIN).all() and
            (abs(pos[0,:,2]-expected) <= .001).all(), "Initial stack")
    for i in range(len(pos)):
        z = pos[i,:,2]
        for big in range(2):
            for small in range(big+1,3):
                if z[big] > z[small] and contact[i,big,small]:
                    raise RuntimeError(f"Larger ring on smaller ring at step {i+1}")
        departures = []
        for pole, stack in enumerate(stacks):
            for level, ring in enumerate(stack):
                dz = z[ring] - (DECK + HALF + HEIGHT*level)
                if dz > .001 or offsets[i,ring,pole] > HOLE-PIN+.0005:
                    departures.append((pole,ring))
                require(dz >= -.001, f"Ring below support at step {i+1}")
        require(len(departures) + int(active is not None) <= 1,
                f"Simultaneous lift at step {i+1}")
        if departures:
            src, r = departures[0]
            require(stacks[src][-1] == r, f"Middle extraction at step {i+1}")
            stacks[src].pop()
            active = (r,src,i)
            clear = False
            entered = None
        if active is None:
            continue
        r,src,start = active
        if z[r]-HALF >= POST_TOP:
            clear = True
            entered = None
            continue
        if z[r]-HALF > POST_TOP-.001:
            continue
        dst = int(offsets[i,r].argmin())
        require(offsets[i,r,dst] <= HOLE-PIN+.0005, f"Missed post at step {i+1}")
        require(clear or dst == src, f"Post changed without clearance at step {i+1}")
        require(entered is None or dst == entered, f"Post changed below tip at step {i+1}")
        entered = dst
        require(not stacks[dst] or stacks[dst][-1] < r, f"Larger ring on smaller ring at step {i+1}")
        dz = z[r] - (DECK+HALF+HEIGHT*len(stacks[dst]))
        require(dz >= -.001, f"Ring missed support at step {i+1}")
        if dz <= .001:
            if dst != src or clear:
                require(held[start:i+1,r].any(), "No robot grip during transfer")
                moves.append(dict(ring=RINGS[r], source=src, destination=dst,
                                  lift_step=start+1, seat_step=i+1))
            stacks[dst].append(r)
            active = None
    require(active is None and stacks == [[], [], [0,1,2]], "Final stack")
    require(len(moves) >= 7, "Incomplete transfers")
    return moves


def measure(poses, held, desk, touching):
    base = Rotation.from_quat(poses[:,0,3:]).as_matrix()
    pos = (poses[:,1:,:3]-poses[:,0:1,:3]) @ base
    ring = Rotation.from_quat(poses[:,1:,3:].reshape(-1,4)).as_matrix().reshape(-1,3,3,3)
    rel = base.transpose(0,2,1)[:,None] @ ring
    require(np.all(rel[:,:,2,2] > 0), "Inverted ring")
    # Intersect each post axis with the ring mid-plane in the measured ring frame.
    delta = POSTS[None,None]-pos[:,:,None,:]
    local = delta @ rel
    axis = rel[:,:,None,2,:]
    xy = local[...,:2] - local[...,2:]*axis[...,:2]/axis[...,2:]
    offsets = np.max(abs(xy),axis=3)
    moves = audit_moves(pos, offsets, touching[:,1:,1:], held[:,1:])
    window = slice(-RATE,None)
    final = DECK + HALF + HEIGHT*np.arange(3)
    require(moves[-1]["seat_step"] <= len(pos)-RATE+1 and not held[window,1:].any(),
            "Released for less than 1 s")
    # Test both faces of the aperture and the narrowest point of the pole clearance.
    slope = np.abs(axis[window,:,:,0:2]/axis[window,:,:,2:])
    through = np.max(abs(xy[window,:,2])+HALF*slope[:,:,0],axis=2)
    require(np.all(through+PIN <= HOLE) and np.all(pos[window,:,2]+HALF < POST_TOP),
            "Right post does not pass through all rings")
    require(np.all(np.abs(pos[window,:,2]-final)<.001)
            and np.linalg.norm(np.ptp(pos[window],axis=0),axis=1).max()<.001, "Unstable stack")
    return dict(moves=moves, post_order=["left","middle","right"], simultaneous_lifts=0,
                middle_extractions=0, larger_on_smaller=0, final_stack=list(RINGS),
                hold_s=1., max_final_offset_mm=float(through.max()*1000))
