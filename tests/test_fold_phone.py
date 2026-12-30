"""Offline plan checks and replay of the complete PhysX trace, including injected faults."""
import argparse
import gzip
import json
import unittest
from pathlib import Path
import numpy as np
from pxr import Sdf, Usd, UsdPhysics
from revobench.tabletop.fold_phone import FoldPhone as Controller
from revobench.tabletop.verify_fold_phone import BODIES, TASK, MODELS, PAIRS, expected_links, read_motion, verify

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
            self.assertFalse(p.GetAttribute("physics:kinematicEnabled").Get())
            self.assertEqual(p.GetAttribute("physxContactReport:threshold").Get(), 0.)

    def test_joint_integrity(self):
        from revobench.tabletop.verify_fold_phone import JOINTS
        physics = Usd.Stage.Open(str(MODELS / (TASK + "_physics.usdc")))
        joints = [p for p in physics.Traverse() if p.IsA(UsdPhysics.Joint)]
        self.assertEqual([p.GetName() for p in joints], list(JOINTS))
        for joint in joints:
            self.assertTrue(joint.IsA(UsdPhysics.RevoluteJoint))
            for i in ("0","1"):
                t = joint.GetRelationship("physics:body"+i).GetTargets()
                self.assertEqual(len(t), 1)
                self.assertIn(str(t[0]).removeprefix("/Objects/"), PAIRS[0])
            if TASK == "proposal_03_pliers_nut":
                self.assertEqual(joint.GetName(),"joint_0")
                self.assertEqual([joint.GetAttribute("physics:"+s+"Limit").Get() for s in ("lower","upper")],[0.,30.])
                self.assertFalse(joint.HasAPI(UsdPhysics.DriveAPI,"angular"))
            else:
                theta = np.deg2rad(joint.GetAttribute("state:angular:physics:position").Get())
                self.assertAlmostEqual(theta, 1.45 if joint.GetName().endswith("left") else -1.45,places=5)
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
        point = [d["steps"]//2, d["actors"].index(a), d["actors"].index(b), 0., .5, depth, 0., 0., 0., 0., 0., nz]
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
    hinge = np.array(d["hinge_rad"])
    hinge[0] = [.76,-.76]
    faults["start"] = reject(d,"initially closed",hinge_rad=hinge)
    hinge[:] = [1.45,-1.45]
    faults["travel"] = reject(d,"Insufficient hinge",hinge_rad=hinge)
    hinge = np.array(d["hinge_rad"])
    hinge[-1] = [0.,0.]
    faults["refold"] = reject(d,"Missing closed return",hinge_rad=hinge)
    poses = d["poses"].copy()
    poses[:,2,2] = poses[0,2,2]
    faults["lift"] = reject(d,"No supported lift",poses=poses)
    z = d["contacts"]
    other = np.where(z[:,1]==67,z[:,2],np.where(z[:,2]==67,z[:,1],-1))
    faults["contact"] = reject(d,"designated shell",contacts=z[~((other>=0)&(other<66))])
    point = [d["steps"]-1,67,d["actors"].index("left_index_DIP_Link"),0.,.15,0.,0.,0.,0.,0.,0.,1.]
    faults["force"] = reject(d,"Final hand force",contacts=np.vstack([z,point]))
    for label,col,v in [("linear",0,.025),("angular",3,.15)]:
        vel = np.array(d["object_velocity"])
        vel[-1,0,col]=v
        faults[label]=reject(d,"Final "+label,object_velocity=vel)
    dh = np.array(d["hinge_velocity"])
    dh[-1,0]=.15
    faults["hinge_speed"]=reject(d,"Final hinge speed",hinge_velocity=dh)
    return {"native_passed":True, "native_result":native, "injected_faults_on_copies_of_trace":faults}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path)
    args, rest = parser.parse_known_args()
    if args.trace:
        print(json.dumps(replay(args.trace), indent=2, allow_nan=False))
    else:
        unittest.main(argv=[__file__, *rest])
