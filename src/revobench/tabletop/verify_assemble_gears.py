"""Replay the same checks on measured 480 Hz poses and PhysX point reports."""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from .safety import require, verify_motion, verify_hand_posture

TASK = 'assemble_gears'
RATE = 480
BODIES = ('large', 'medium', 'small', 'base')
MASSES = {'large': 0.05000000074505806, 'medium': 0.05000000074505806, 'small': 0.05000000074505806}
SCALES = [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
KINEMATIC = ('base',)
PAIRS = (('large', 'medium', 'small'), ('large', 'medium', 'small'))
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


PITCH = np.array([60,40,20])
OFFSET = np.array([-.03025,.02025,.05075])
RADIUS = np.array([.031,.021,.011])


@lru_cache
def gear_geometry():
    from pxr import Usd, UsdPhysics, UsdGeom
    s = Usd.Stage.Open(str(MODELS / (TASK+"_physics.usdc")))
    require(not any(p.IsA(UsdPhysics.Joint) for p in s.Traverse()), "No gear drives allowed")
    count = []
    for j, name in enumerate(BODIES[:3]):
        body = s.GetPrimAtPath("/Objects/"+name)
        require(not body.GetAttribute("physics:kinematicEnabled").Get(), "Kinematic wheel")
        cols = [p for p in Usd.PrimRange(body) if p.HasAPI(UsdPhysics.CollisionAPI)
                and p.GetAttribute("physics:collisionEnabled").Get()]
        require(len(cols)==1 and cols[0].GetAttribute("physics:approximation").Get()=="sdf"
                and cols[0].GetAttribute("physxSDFMeshCollision:sdfResolution").Get()>=256, "Gear SDF")
        p = cols[0]
        v = np.array(p.GetAttribute("points").Get(),float)
        m = np.asarray(UsdGeom.Xformable(p).GetLocalTransformation())
        v = v@m[:3,:3]+m[3,:3]
        z = (v[:,0]-OFFSET[j])+1j*v[:,1]
        require(abs(abs(z).max()-RADIUS[j]) < .0001, "Invalid tooth radius")
        phase = np.angle(z[abs(z)>abs(z).max()-.0004])
        score, teeth = max((abs(np.exp(1j*phase*m).mean()),m) for m in range(5,105))
        require(score>.65 and teeth==PITCH[j], "Tooth profile")
        count.append(teeth)
    return tuple(count)


def check(e):
    teeth = gear_geometry()
    drive = np.char.startswith(e.phase, "drive_")
    turn = e.phase == "drive_turn"
    require(drive.any() and turn.any(), "Missing drive")
    lo, hi = np.flatnonzero(turn)[[0,-1]]
    start = np.flatnonzero(drive)[0]
    require(start >= RATE and hi+RATE < e.n, "Missing withdrawal")
    objects = BODIES[:3]
    robot = np.isin(e.a, np.arange(66)) | np.isin(e.b, np.arange(66))
    for name in objects[1:]:
        require(not np.any((pair(e,name)>=0) & robot & drive[e.i]), "Direct follower contact "+name)
    right = np.isin(pair(e,objects[0]), [j for j,n in enumerate(e.names) if n.startswith("right_")])
    driving = right & turn[e.i] & (e.force>0)
    require(driving.any(), "No hand input")
    wheel = []
    theta = []
    base = e.pose[:,3]
    require(np.max(np.linalg.norm(base[:,:3]-[0,.52,.8245],axis=1)) < 1.e-5, "Shaft base moved")
    for j,name in enumerate(objects):
        pose = e.pose[:,j]
        rot = matrix(pose)
        bore = pose[:,:3]+rot@np.array([OFFSET[j],0,.005])
        top = bore+.020*rot[:,:,2]
        require(np.linalg.norm(bore[0,:2]-[OFFSET[j],.52])>.06, "Not initially loose")
        require(bore[:start,2].max()>.865 and np.any((pair(e,name)>=0) & robot & (e.i<start) & (e.force>0)), "Not assembled")
        dist = np.linalg.norm(np.stack((bore,top))[:,:,:2]-[OFFSET[j],.52],axis=2)
        height = abs(bore[:,2]-.8295)+RADIUS[j]*np.linalg.norm(rot[:,:2,2],axis=1)
        seated = slice(start-RATE,None)
        require(np.max(dist[:,seated]) < .0015 and rot[seated,2,2].min()>.995 and
                np.max(height[seated])<=.002, "Unseated "+name)
        drift=[]
        for a,b in ((start-RATE,start),(e.n-RATE,e.n)):
            free = (e.i>=a)&(e.i<b)&robot&(pair(e,name)>=0)
            require(not np.any(free), "Release contact "+name)
            v = bore[a:b]
            d = float(np.linalg.norm(v-v[-1],axis=1).max())
            require(d<=.002, "Seat drift "+name)
            drift.append(d*1000)
        wheel.append(dict(gear=name, max_axis_error_mm=float(1000*dist[:,seated].max()),
                          seat_error_mm=float(1000*height[seated].max()), drift_mm=drift))
        theta.append(np.unwrap(np.arctan2(rot[lo:hi+1,1,0],rot[lo:hi+1,0,0])))
    theta = np.array(theta).T
    theta -= theta[0].copy()
    travel = theta[-1]
    require(abs(travel[0]) >= .5, "Insufficient input rotation")
    target = np.array([-teeth[0]/teeth[1], teeth[0]/teeth[2]])
    ratio = travel[1:]/travel[0]
    require(np.all(ratio*target>0), "Wrong direction")
    error = abs(ratio/target-1)
    require(np.max(error)<=.15, "Gear ratio")
    # Every substantial advance of the input must advance each follower.
    signed = theta*np.sign(travel)
    steps = np.arange(.12,abs(travel[0]),.12)
    times = np.searchsorted(np.maximum.accumulate(signed[:,0]), steps)
    progress = np.diff(signed[np.r_[0,times],1:], axis=0)
    require(len(progress)>0 and np.all(progress>0), "Stalled follower")
    mesh = []
    for j in [0,1]:
        both = (pair(e,objects[j]) == e.names.index(objects[j+1])) & turn[e.i] & (e.force>0)
        # Actual SDF contacts must lie on both toothed annuli, not on the shaft.
        for h in (j,j+1):
            pos = e.pose[e.i[both],h]
            require(len(pos)>0, "Missing tooth contact")
            rel = local(e.xyz[both,None,:],pos)[:,0]-[OFFSET[h],0,.005]
            r = np.linalg.norm(rel[:,:2],axis=1)
            require(np.all((r>RADIUS[h]-.003)&(r<=RADIUS[h]+.0006)&
                           (rel[:,2]>=-.0005)&(rel[:,2]<=.0205)), "Not tooth contact")
        mesh.append(dict(pair=list(objects[j:j+2]), loaded_substeps=int(len(np.unique(e.i[both]))),
                         peak_N=float(e.force[both].max())))
    return dict(seated=3, wheel=wheel, teeth=teeth, input_gear=objects[0],
                angle_rad=travel.tolist(), ratios=ratio.tolist(), relative_error=error.tolist(),
                contact_mesh=mesh, direct_follower_contacts=0, stalls=0,
                min_follower_increment_rad=progress.min(0).tolist(), input_points=int(driving.sum()))
