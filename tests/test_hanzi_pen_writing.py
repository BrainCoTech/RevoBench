"""Offline plan checks and replay of the complete PhysX trace, including injected faults."""
import argparse
import gzip
import json
import unittest
from pathlib import Path
import numpy as np
from pxr import Sdf, Usd, UsdPhysics
from revobench.tabletop.hanzi_writing import HanziWriting as Controller
from revobench.tabletop.verify_hanzi_writing import BODIES, TASK, MODELS, PAIRS, KINEMATIC, expected_links, read_motion, verify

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

    def test_strokes(self):
        from revobench.tabletop.verify_hanzi_writing import strokes
        states, chars, ids, goals = strokes()
        down = states == 'pen_down'
        self.assertEqual(38, len(set(zip(chars[down], ids[down]))))
        self.assertEqual(4, len(np.unique(chars[down])))
        self.assertTrue(np.isfinite(goals).all())
        self.assertLessEqual(abs(np.diff(read_motion()[1], axis=0)).max()*60, 1.95)


    def test_tripod(self):
        from types import SimpleNamespace
        from revobench.tabletop.verify_hanzi_writing import tripod
        robot = ["right_" + f + "_DIP_Link" for f in ("thumb", "index", "middle")]
        robot += ["right_hand_base_link", "right_index_MCP_Link", "right_middle_PIP_Link"]
        e = SimpleNamespace(data={"robot_links": robot}, n=8, names=robot+["pen", "writing_board"],
                            a=np.array([6, 1, 6, 7]), b=np.array([0, 6, 2, 6]), pad=np.array([1, 1, 1, 0], bool),
                            i=np.array([0, 1, 2, 7]), force=np.ones(4)*.16, c=np.zeros((4, 13)))
        self.assertEqual(tripod(e)[1]["three_pad_ticks"], 1)
        for actor in (3, 4, 5, 2):
            e.a[-1], e.pad[-1] = actor, False
            with self.assertRaisesRegex(RuntimeError, "Non-pad pen contact at substep 7"):
                tripod(e)
        e.a[-1], e.force[2] = 7, 0.
        with self.assertRaisesRegex(RuntimeError, "Missing tripod pad"):
            tripod(e)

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
    from revobench.tabletop.verify_hanzi_writing import strokes
    state, _, _, _ = strokes()
    c = d["contacts"]
    nib = c[:, 12] == 1
    faults["hover_writing"] = reject(d, "No nib force", contacts=c[~nib])
    first = native["physics"]["strokes"][0]
    time = c[:, 0]/8
    omit = nib & (time >= first["start"]) & (time < first["stop"])
    faults["single_hover_stroke"] = reject(d, "No nib force", contacts=c[~omit])
    poses = d["poses"].copy()
    j = native["physics"]["transfers"][0]["first_step"]
    poses[j, 0, 2] -= .012
    faults["drag"] = reject(d, "Pen drag", poses=poses)
    poses = d["poses"].copy()
    poses[j, 0, 2] -= .09
    faults["drop"] = reject(d, "Dropped or tilted pen", poses=poses)
    poses = d["poses"].copy()
    s = slice(first["start"]*8, first["stop"]*8)
    poses[s, 0, 0] += .009
    bad = c.copy()
    bad[omit, 6] += .009
    faults["off_path"] = reject(d, "Stroke path", poses=poses, contacts=bad)


    contact("pen_palm", "pen", "right_hand_base_link", .01, "Non-pad pen contact")
    contact("pen_mcp", "right_index_MCP_Link", "pen", .01, "Non-pad pen contact")
    contact("pen_pip", "pen", "right_middle_PIP_Link", .01, "Non-pad pen contact")
    contact("pen_shell", "right_thumb_DIP_Link", "pen", .01, "Non-pad pen contact")
    contact("middle_index", "right_middle_DIP_Link", "right_index_DIP_Link", .01, "self-collision")

    return dict(native_passed=True, native_result=native, injected_faults_on_copies_of_trace=faults)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path)
    args, rest = parser.parse_known_args()
    if args.trace:
        print(json.dumps(replay(args.trace), indent=2, allow_nan=False))
    else:
        unittest.main(argv=[__file__, *rest])
