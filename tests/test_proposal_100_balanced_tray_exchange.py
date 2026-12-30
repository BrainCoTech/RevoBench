"""Offline plan checks and replay of the complete PhysX trace, including injected faults."""
import argparse
import gzip
import json
import unittest
from pathlib import Path
import numpy as np
from pxr import Sdf, Usd, UsdPhysics
from revobench.tabletop.tray_exchange import TrayExchange as Controller
from revobench.tabletop.verify_tray_exchange import FIXED, PHYS, BODIES, TASK, MODELS, PAIRS, expected_links, read_motion, verify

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
            p = physics.GetPrimAtPath("/"+PHYS[BODIES.index(name)])
            self.assertTrue(p.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertTrue(p.GetAttribute("physics:rigidBodyEnabled").Get())
            self.assertEqual(bool(p.GetAttribute("physics:kinematicEnabled").Get()), name in FIXED)
            self.assertEqual(p.GetAttribute("physxContactReport:threshold").Get(), 0.)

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
    ix=native['physics']['exchange_start_step']
    for idx in (1,2):
        a=poses.copy()
        a[-1,idx,:2]=a[-1,0,:2]
        faults['swap_'+str(idx)]=reject(d,'Can swap error',poses=a)
        a=poses.copy()
        a[ix+11,idx,1]+=.04
        faults['slide_'+str(idx)]=reject(d,'can slide',poses=a)
    a=poses.copy()
    a[ix,0,3:]=[2**-.5,0.,0.,2**-.5]
    faults['tilt']=reject(d,'Tray tilt',poses=a)
    a=poses.copy()
    a[ix,0,2]=a[0,0,2]
    faults['on_table']=reject(d,'Tray on desk',poses=a)
    a=poses.copy()
    a[ix,1,2]=a[ix,0,2]-.03
    faults['drop']=reject(d,'Can dropped',poses=a)
    c=d['contacts']
    i=d['actors'].index('tray')
    hands=np.array([j for j,n in enumerate(d['actors']) if n.startswith(('left_', 'right_'))])
    keep=~(((c[:,1]==i)&np.isin(c[:,2],hands))|((c[:,2]==i)&np.isin(c[:,1],hands)))
    faults['support']=reject(d,'Unsupported tray',contacts=c[keep])

    return {"native_passed":True, "native_result":native, "injected_faults_on_copies_of_trace":faults}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path)
    args, rest = parser.parse_known_args()
    if args.trace:
        print(json.dumps(replay(args.trace), indent=2, allow_nan=False))
    else:
        unittest.main(argv=[__file__, *rest])
