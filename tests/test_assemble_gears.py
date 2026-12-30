"""Offline plan checks and replay of the complete PhysX trace, including injected faults."""
import argparse
import gzip
import json
import unittest
from pathlib import Path
import numpy as np
from pxr import Sdf, Usd, UsdPhysics
from revobench.tabletop.assemble_gears import AssembleGears as Controller
from revobench.tabletop.verify_assemble_gears import BODIES, TASK, MODELS, PAIRS, KINEMATIC, expected_links, read_motion, verify

class Package(unittest.TestCase):
    def test_assets(self):
        for suffix in ("", "_physics", "_motion"):
            p = MODELS / (TASK + suffix + ".usdc")
            self.assertFalse(Sdf.Layer.FindOrOpen(str(p)).GetExternalReferences())
        s = Usd.Stage.Open(str(MODELS.parent / "scenes" / (TASK + ".usda")))
        physics = Usd.Stage.Open(str(MODELS / (TASK + "_physics.usdc")))
        self.assertEqual(len(expected_links()), 66)
        self.assertTrue(s.GetPrimAtPath("/World/Detail"))
        self.assertEqual(Controller.pairs, PAIRS)
        for names in PAIRS:
            for name in ((names,) if isinstance(names, str) else names):
                self.assertIn(name, BODIES)
                self.assertTrue(s.GetPrimAtPath("/World/Objects/" + name))
        for name in BODIES:
            p = physics.GetPrimAtPath("/Objects/"+name)
            self.assertTrue(p.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertTrue(p.GetAttribute("physics:rigidBodyEnabled").Get())
            self.assertEqual(bool(p.GetAttribute("physics:kinematicEnabled").Get()), name in KINEMATIC)
            self.assertEqual(p.GetAttribute("physxContactReport:threshold").Get(), 0.)

    def test_tooth_profiles(self):
        from revobench.tabletop.verify_assemble_gears import gear_geometry
        self.assertEqual((60,40,20), gear_geometry())
        labels, _ = read_motion()
        self.assertGreater(labels.index("drive_turn"),labels.index("small_release"))
        self.assertGreaterEqual(labels.count("drive_free"),60)


    def test_motion(self):
        labels, q = read_motion()
        self.assertEqual(q.shape, (len(labels), 2, 28))
        self.assertTrue(np.isfinite(q).all())
        self.assertLessEqual(abs(np.diff(q, axis=0)).max()*60, 2.)

def reject(data, pattern, **injected):
    try:
        verify({**data, **injected})
    except RuntimeError as exc:
        if pattern in str(exc):
            return str(exc)
        raise
    raise AssertionError("Accepted " + pattern)

def replay(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        d = json.load(stream)
    for key in ("poses","hand_xyzw","contacts","elbow_m","measured","velocity_m_s","fingertip_poses","command","bounds"):
        d[key] = np.asarray(d[key])
    native = verify(d)
    faults = {}
    def contact(label, a, b, depth, reason, nz=1.):
        point = [d["steps"]//2, d["actors"].index(a), d["actors"].index(b), 0., .5, depth, 0., 0., 0., 0., 0., nz, 0.]
        faults[label] = reject(d, reason, contacts=np.vstack((d["contacts"],point)))
    contact("self","Link4_L","Link4_R",.02,"self-collision")
    contact("table","right_index_DIP_Link","Table",.01,"hit the table")
    contact("rigid",BODIES[0],"Table",.501,"Rigid penetration")
    palms = d["hand_xyzw"].copy()
    palms[0,1] = [0., -2**-.5, 0., 2**-.5]
    faults["palm"] = reject(d, "Palm turned up", hand_xyzw=palms)
    measured = d["measured"].copy()
    measured[0,0,0] = d["bounds"][0,0,1]+1.e-7
    faults["overrun"] = reject(d, "Measured overrun", measured=measured)
    elbow = d["elbow_m"].copy()
    elbow[0,1] = 1.270001
    faults["elbow"] = reject(d, "Elbow height", elbow_m=elbow)
    faults["incomplete"] = reject(d, "Incomplete run", steps=d["steps"]-1)
    c = d["contacts"]
    phase = np.repeat(d["phase"],8)
    drive = np.flatnonzero(phase == "drive_turn")
    names = d["actors"]
    for gear in BODIES[1:3]:
        row = np.array([drive[len(drive)//2], names.index("right_index_DIP_Link"), names.index(gear),
                        1,.1,.05,0.,.52,.84,0.,0.,1.,0.])
        faults["direct_"+gear] = reject(d, "Direct follower", contacts=np.vstack([c, row]))
    a,b = c[:,1:3].astype(int).T
    hits = np.isin(a,[names.index("large"), names.index("medium")]) & np.isin(b,[names.index("large"),names.index("medium")])
    faults["no_mesh"] = reject(d, "Missing tooth contact", contacts=c[~hits])
    from scipy.spatial.transform import Rotation
    for j,factor,reason in ((0,.1,"Insufficient input"),(1,-1.,"Wrong direction"),(2,.62,"Gear ratio")):
        x = d["poses"].copy()
        pos = x[drive,j,:]
        old = Rotation.from_quat(pos[:,3:])
        v = np.array([[ -.03025, .02025, .05075][j],0,.005])
        ang = np.unwrap(old.as_euler('xyz')[:,2])
        rot = Rotation.from_euler("z",(ang-ang[0])*(factor-1))*old
        x[drive,j,:3] += old.apply(v)-rot.apply(v)
        x[drive,j,3:] = rot.as_quat()
        faults["rotation_"+str(j)] = reject(d, reason, poses=x)
    poses = d["poses"].copy()
    poses[-1,2,2] += .0025
    faults["unseated"] = reject(d,"Unseated",poses=poses)


    return dict(native_passed=True, native_result=native, injected_faults_on_copies_of_trace=faults)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path)
    args, rest = parser.parse_known_args()
    if args.trace:
        print(json.dumps(replay(args.trace), indent=2, allow_nan=False))
    else:
        unittest.main(argv=[__file__, *rest])
