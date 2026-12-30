"""Offline plan checks and replay of the complete PhysX trace, including injected faults."""
import argparse
import gzip
import json
import unittest
from pathlib import Path
import numpy as np
from pxr import Sdf, Usd, UsdPhysics
from revobench.tabletop.remote_regrasp import RemoteRegrasp as Controller
from revobench.tabletop.verify_remote_regrasp import PHYSICS_PATH, HINGE, BODIES, TASK, MODELS, PAIRS, expected_links, read_motion, verify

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
            p = physics.GetPrimAtPath(PHYSICS_PATH[name])
            self.assertTrue(p.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertTrue(p.GetAttribute("physics:rigidBodyEnabled").Get())
            self.assertFalse(p.GetAttribute("physics:kinematicEnabled").Get())
            self.assertEqual(p.GetAttribute("physxContactReport:threshold").Get(), 0.)

        if HINGE:
            hinges = []
            for p in physics.Traverse():
                if p.IsA(UsdPhysics.RevoluteJoint):
                    self.assertEqual(p.GetAttribute("drive:angular:physics:stiffness").Get(), 0.)
                    self.assertEqual(p.GetAttribute("drive:angular:physics:targetPosition").Get(), 0.)
                    hinges.append([p.GetRelationship("physics:body1").GetTargets()[0].name,
                                   p.GetAttribute("physics:lowerLimit").Get(), p.GetAttribute("physics:upperLimit").Get()])
            self.assertEqual(sorted(hinges), sorted(HINGE))

    def test_fixed_start(self):
        from revobench.tabletop.verify_remote_regrasp import INITIAL
        from pxr import UsdGeom
        from scipy.spatial.transform import Rotation
        s = Usd.Stage.Open(str(MODELS / (TASK + "_physics.usdc")))
        for name, pose in zip(BODIES, INITIAL, strict=True):
            p = s.GetPrimAtPath(PHYSICS_PATH[name])
            m = np.asarray(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0).RemoveScaleShear()).T
            np.testing.assert_allclose(m[:3,3], pose[:3], rtol=0., atol=1.e-7)
            np.testing.assert_allclose(m[:3,:3], Rotation.from_quat(pose[3:]).as_matrix(), rtol=0., atol=1.e-6)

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
    poses = d["poses"].copy()
    contact("left", BODIES[0],"left_index_DIP_Link",0.,"Left contact")
    a,b = native["physics"]["turn_steps"]
    row = [(a+b)//2,d["actors"].index(BODIES[0]),d["actors"].index("Table"),0.,.001,0.,0.,0.,0.,0.,0.,1.]
    faults["borrow_table"] = reject(d,"Table-assisted rotation",contacts=np.vstack([d["contacts"],row]))
    poses[a:b+1,0,2] = .83
    faults["clearance"] = reject(d,"Remote clearance",poses=poses)
    hands = d["hand_xyzw"].copy()
    hands[a:b+1,1,:] = d["poses"][a:b+1,0,3:]
    faults["wrist_only"] = reject(d,"Insufficient in-hand rotation",hand_xyzw=hands)
    c = d["contacts"].copy()
    for name in d["robot_links"]:
        if name.startswith("right_"):
            c[:,1:3][c[:,1:3]==d["actors"].index(name)]=d["actors"].index("right_thumb_DIP_Link")
    faults["no_gait"] = reject(d,"No finger gait",contacts=c)
    poses=d["poses"].copy()
    poses[-1,0,3:]=[1.,0.,0.,0.]
    faults["button"] = reject(d,"Button normal",poses=poses)
    poses[-1,0,3:]=[0.,0.,0.,1.]
    faults["emitter"] = reject(d,"Emitter direction",poses=poses)

    return {"native_passed":True, "native_result":native, "injected_faults_on_copies_of_trace":faults}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path)
    args, rest = parser.parse_known_args()
    if args.trace:
        print(json.dumps(replay(args.trace), indent=2, allow_nan=False))
    else:
        unittest.main(argv=[__file__, *rest])
