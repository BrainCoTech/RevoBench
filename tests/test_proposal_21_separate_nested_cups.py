"""Independent COW package tests and --trace replay with deliberate faults."""
import argparse
import gzip
import json
import sys
import unittest
from types import SimpleNamespace

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils

from revobench.tabletop import TASKS, PAIRS
from revobench.tabletop.separate_cups import SeparateCups, PAIRS_SPEC, plan
from revobench.tabletop import verify_separate_cups as v
from revobench.pip import get_pip_spec, should_show_pip, has_camera

TASK = 'proposal_21_separate_nested_cups'
BOUNDS = np.asarray([[[-3.1066997051239014, 3.1066997051239014], [-2.0943996906280518, 2.0943996906280518],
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
  [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982]]])
ASSETS = v.MODELS.parent
SCENE = ASSETS / "scenes" / (TASK+".usda")


def asset_check():
    allowed = {"OmniPBR.mdl","OmniGlass.mdl","OmniPBR_Opacity.mdl","OmniSurface.mdl","gltf/pbr.mdl"}
    count = 0
    for layer in [SCENE] + [v.MODELS/(TASK+end+".usdc") for end in ("","_physics","_motion")]:
        refs = [item for group in UsdUtils.ExtractExternalReferences(str(layer)) for item in group]
        if layer==SCENE:
            if refs != ["../models/"+TASK+".usdc"]:
                raise AssertionError(refs)
        for ref in refs:
            if ref in allowed:
                continue
            path = (layer.parent/ref).resolve()
            if (path.suffix in {".usdc",".usd",".usda"} and layer!=SCENE) or ref.startswith("/") or (
                    not path.is_relative_to(ASSETS.resolve()) or not path.is_file()):
                raise AssertionError((layer, ref))
            count += 1
    return {"usd_external_refs":0,"resolved_package_paths":count,"layers":4}


def reject(expected, operation):
    try:
        operation()
    except RuntimeError as exc:
        if expected in str(exc):
            return str(exc)
        raise
    raise AssertionError("Accepted injection "+expected)


class PackageTests(unittest.TestCase):
    def test_models_and_registration(self):
        self.assertIs(TASKS[TASK], SeparateCups)
        self.assertEqual(PAIRS[SeparateCups.target], PAIRS_SPEC)
        self.assertEqual(asset_check()["usd_external_refs"],0)
        stage = Usd.Stage.Open(str(SCENE))
        physics = Usd.Stage.Open(str(v.MODELS/(TASK+"_physics.usdc")))
        self.assertTrue(stage.GetPrimAtPath("/World/Robot/Model"))
        for name in ("Detail","FullArm"):
            self.assertTrue(UsdGeom.Camera.Get(stage,"/World/"+name))
        for n,display in zip(v.BODIES,v.VISIBLE,strict=True):
            p = physics.GetPrimAtPath("/Objects/"+n)
            a = stage.GetPrimAtPath("/World/Objects/"+display)
            self.assertTrue(p.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertEqual(bool(p.GetAttribute("physics:kinematicEnabled").Get()), n=="base")
            self.assertEqual(p.GetAttribute("physxContactReport:threshold").Get(),0.)
            self.assertGreater(p.GetAttribute("physics:mass").Get(),0.)
            self.assertTrue(any(q.HasAPI(UsdPhysics.CollisionAPI) for q in Usd.PrimRange(p)))
            self.assertTrue(any(q.IsA(UsdGeom.Gprim) for q in Usd.PrimRange(a)))
            np.testing.assert_allclose(np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(p)),
                                       np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(a)),atol=1e-7)
        for target in PAIRS_SPEC:
            for n in target if isinstance(target,tuple) else (target,):
                self.assertTrue(stage.GetPrimAtPath("/World/Objects/"+n))
        spec = get_pip_spec(TASK)
        self.assertTrue(has_camera(stage,spec))
        stages = {label for label,q in plan(SimpleNamespace(bounds=BOUNDS))}
        self.assertTrue(spec.active_stages)
        for key in spec.active_stages:
            self.assertTrue(any(key.casefold() in s.casefold() for s in stages),key)
        active = {s for s in stages if should_show_pip(spec,enabled=True,running=True,status_text=s,mode="adaptive")}
        self.assertTrue(active and stages-active)

    def test_motion_and_limits(self):
        stage = Usd.Stage.Open(str(v.MODELS/(TASK+"_motion.usdc")))
        root = stage.GetDefaultPrim()
        self.assertEqual([root],list(stage.Traverse()))
        self.assertEqual(stage.GetTimeCodesPerSecond(),60)
        self.assertEqual([a.GetName() for a in root.GetAuthoredProperties()], ["jointTargetsRad"])
        q = np.asarray(root.GetAttribute("jointTargetsRad").Get()).reshape(-1,2,28)
        self.assertEqual(q.shape,(v.TICKS,2,28))
        self.assertLessEqual(v.limits(q,BOUNDS,True),2.)
        frames = plan(SimpleNamespace(bounds=BOUNDS))
        np.testing.assert_array_equal(np.array([f[1] for f in frames]),q.reshape(-1,56))
        bad = q.copy()
        bad[0,0,0] = BOUNDS[0,0,1] + 1.e-7
        reject("Joint limit",lambda:v.limits(bad,BOUNDS,True))
        bad[0,0,0] = BOUNDS[0,0,0]
        bad[1,0,0] = BOUNDS[0,0,1]
        reject("Joint speed",lambda:v.limits(bad,BOUNDS,True))

    def test_table_names_and_contact_direction(self):
        body = v.VISIBLE[0]
        link = "Link4_L"
        def contact(a, b, normal):
            return [a, b, "rigid", 1., 0., 0., 0., 0., 0., 0., normal]
        rows = [[contact(body,"desk",1.)], [contact("Table",body,-1.)],
                [contact(body,"other",1.)], [contact(body,"desk",-1.)]]
        desk = v.audit_contacts(rows, {link})[2]
        self.assertEqual(desk[:,0].tolist(), [True, True, False, False])
        for name in ("Table", "desk"):
            depths = v.audit_contacts([[contact(link,name,1.)]], {link})[0]
            with self.assertRaisesRegex(RuntimeError,"hit the table"):
                v.verify_motion(1., depths, {link}, worktops=v.WORKTOPS)

    def test_analytic_faults(self):
        self.assertTrue(analytic())


def replay(path):
    with (gzip.open if path.suffix==".gz" else open)(path,"rt",encoding="utf8") as file:
        data=json.load(file)
    for key in ("measured_rad","poses_m_xyzw","elbow_m","hand_xyzw","bounds_rad","command_rad"):
        data[key]=np.array(data[key])
    result=v.verify(data)
    rejects={}
    mid=data["steps"]//2
    for name,a,b,depth,reason in (
            ("self","Link4_L","Link4_R",.01,"self-collision"),
            ("table","Link4_L","desk",.01,"hit the table"),
            ("rigid",v.VISIBLE[0],"desk",.501,"Rigid penetration")):
        rows=data["contacts"].copy()
        rows[mid]=[*rows[mid],[a,b,"rigid",1.,depth,0.,0.,0.,0.,0.,1.]]
        rejects[name]=reject(reason,lambda:v.verify({**data,"contacts":rows}))
    for key,idx,val,phrase in (
            ("elbow_m",(mid,0),1.27001,"Elbow height"),
            ("measured_rad",(mid,1,8),BOUNDS[1,8,1]+1.e-7,"Joint limit"),
            ("hand_xyzw",(mid,0),[0.,-2**-.5,0.,2**-.5],"Palm turned up")):
        bad=data[key].copy()
        bad[idx]=val
        rejects[key]=reject(phrase,lambda:v.verify({**data,key:bad}))
    rejects["links"]=reject("Incomplete reporting",lambda:v.verify({**data,"robot_links":[]}))
    rejects["sample"]=reject("Missing 480",lambda:v.verify({**data,"step":data["step"][:-1]}))
    _,held,desk,touching,_=v.audit_contacts(data["contacts"],v.expected_links())
    rejects.update(inject(data["poses_m_xyzw"],held,desk,touching))
    return dict(source=path.name, native_passed=True, native_result=result,
                analytic_fixture_rejections=analytic(), injected_faults_on_copies_of_trace=rejects,
                rejected=len(rejects), attempts=len(rejects), **asset_check())


class CupSupportTests(unittest.TestCase):
    def test_unreported_stationary_support(self):
        n = 2*v.RATE + 3
        pose = np.zeros((n,2,7))
        pose[:,:,6] = 1.
        top = v.table_top_z()
        bottom = np.full((2*v.RATE,2), top)
        contact = np.zeros((n,2),bool)
        contact[1] = True
        hand = np.zeros((n,2,2),bool)
        other = np.zeros_like(hand)
        def check():
            return v.check_support(pose,hand,contact,other,bottom)
        self.assertEqual(check()["last_support_step"], [2,2])
        for signal in (hand,other):
            signal[2,0,1] = True
            reject("Missing continuous table support", check)
            signal[2,0,1] = False
        pose[2:,1,0] = 1.e-7
        reject("Missing continuous table support", check)
        contact[2,1] = True
        self.assertEqual(check()["last_support_step"], [2,3])
        for sign in (-1., 1.):
            bottom[-1,0] = top + sign*.00201
            reject("Cup off table", check)


def analytic():
    pos=np.zeros((1,2,3))
    pos[0,1,0]=.02
    rot=np.tile(np.eye(3),(1,2,1,1))
    return {"wall":reject("Cup wall intersection",lambda:v.wall_test(pos,rot))}


def inject(p,h,d,t):
    bad=p.copy()
    bad[len(p)//2,0,0]+=.03
    result={"outer":reject("Outer cup moved",lambda:v.measure(bad,h,d,t))}
    bad=p.copy()
    bad[-1,1,:2]=bad[-1,0,:2]
    result["separation"]=reject("Final separation",lambda:v.measure(bad,h,d,t))
    held=h.copy()
    held[-1,0,0]=True
    result["release"]=reject("Cups still held",lambda:v.measure(p,held,d,t))
    missing=d.copy()
    missing[:,1]=False
    result["no_table_contact"]=reject("Missing continuous table support",lambda:v.measure(p,h,missing,t))
    shifted=p.copy()
    shifted[-1,0,0]+=1.e-6
    silent=d.copy()
    silent[-1,0]=False
    result["moved_after_contact"]=reject("Missing continuous table support",
                                         lambda:v.measure(shifted,h,silent,t))
    raised=p.copy()
    raised[-2*v.RATE:,1,2]+=.005
    result["floating_cup"]=reject("Cup off table",lambda:v.measure(raised,h,d,t))
    return result


if __name__=="__main__":
    from pathlib import Path
    parser=argparse.ArgumentParser()
    parser.add_argument("--trace",type=Path)
    args,rest=parser.parse_known_args()
    if args.trace:
        print(json.dumps(replay(args.trace),indent=2,allow_nan=False))
    else:
        unittest.main(argv=[__file__,*rest])
