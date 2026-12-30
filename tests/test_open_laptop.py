"""Offline plan checks and replay of the complete PhysX trace, including injected faults."""
import argparse
import gzip
import json
import unittest
from pathlib import Path
import numpy as np
from pxr import Sdf, Usd, UsdPhysics
from revobench.tabletop.open_laptop import OpenLaptop as Controller
from revobench.tabletop.verify_open_laptop import BODIES, TASK, MODELS, PAIRS, KINEMATIC, expected_links, read_motion, verify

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

    def test_passive_hinge(self):
        from revobench.tabletop.verify_open_laptop import mechanism
        self.assertLessEqual(mechanism(), .05)
        labels, _ = read_motion()
        self.assertLess(labels.index("probe"),labels.index("open"))
        self.assertGreaterEqual(labels.count("free"),30)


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
    faults["preopen_10deg"] = reject(d, "Pre-opened", initial_hinge_rad=float(np.deg2rad(10)))
    a,b = d["contacts"][:,1:3].astype(int).T
    phases = np.repeat(d["phase"],8)
    display = d["actors"].index("displayer")
    r = d["actors"].index("right_thumb_DIP_Link")
    row = [0.,r,display,1.,.25,.1,.06,.336,.84,0.,0.,1.,0.]
    faults["already_held"] = reject(d,"Supported start",contacts=np.vstack((d["contacts"],row)))
    pry = ((a==display)|(b==display)) & ((a<66)|(b<66)) & np.isin(phases[d["contacts"][:,0].astype(int)], ["probe","pry"])
    faults["no_pry"] = reject(d,"No pry contact",contacts=d["contacts"][~pry])
    row[0]=d["steps"]-1
    faults["not_released"] = reject(d,"Hand force after release",contacts=np.vstack((d["contacts"],row)))
    for axis,delta,reason in ((0,.035,"Base displacement"),(2,.004,"Base lift")):
        x=d["poses"].copy()
        x[-1,:,axis]+=delta
        faults[reason]=reject(d,reason,poses=x)
    from scipy.spatial.transform import Rotation
    for span,rad,why in [(slice(-240,None),1.10,"Insufficient opening"),(-1,1.31,"Lid drift")]:
        angles=np.array(d["hinge_rad"])
        new = rad if isinstance(span,slice) else (1.31 if angles[-240]>1.41 else 1.55)
        x=d["poses"].copy()
        angles[span]=new
        x[span,0,3:]=(Rotation.from_quat(x[span,1,3:])*Rotation.from_euler("x",np.deg2rad(91)-new)).as_quat()
        faults[why]=reject(d,why,poses=x,hinge_rad=angles)


    return dict(native_passed=True, native_result=native, injected_faults_on_copies_of_trace=faults)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path)
    args, rest = parser.parse_known_args()
    if args.trace:
        print(json.dumps(replay(args.trace), indent=2, allow_nan=False))
    else:
        unittest.main(argv=[__file__, *rest])
