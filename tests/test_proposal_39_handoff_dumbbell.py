"""Exercise public assets, a recorded 480 Hz trace and deliberate violations."""
import argparse
from types import SimpleNamespace
import unittest
from pathlib import Path
import numpy as np
from revobench.tabletop import handoff_dumbbell as ctl
from revobench.tabletop import verify_handoff_dumbbell as v

def assets():
    from pxr import Usd, UsdUtils, UsdPhysics
    model=v.MODELS
    for end in ('','_motion','_physics'):
        path=str(model/(v.TASK+end+'.usdc'))
        assert not any(UsdUtils.ExtractExternalReferences(path)),path
    scene=model.parent/'scenes'/(v.TASK+'.usda')
    refs={str(x) for group in UsdUtils.ExtractExternalReferences(str(scene)) for x in group}
    assert refs=={'../models/studio.usdc','../models/'+v.TASK+'.usdc'},refs
    visual=Usd.Stage.Open(str(scene))
    physics=Usd.Stage.Open(str(model/(v.TASK+'_physics.usdc')))
    names=set()
    for group in ctl.PAIRS[ctl.TARGET]:
        names.update(group if isinstance(group,tuple) else [group])
    assert names=={v.BODIES[i] for i in v.LOAD_TARGETS}
    for body in names:
        assert visual.GetPrimAtPath('/World/Objects/'+body)
        p=physics.GetPrimAtPath('/'+body)
        assert p and p.HasAPI(UsdPhysics.RigidBodyAPI)
        assert any(x.HasAPI(UsdPhysics.CollisionAPI) for x in Usd.PrimRange(p))
    plan=ctl.plan(SimpleNamespace(home=v.EXPECTED_HOME,bounds=v.EXPECTED_BOUNDS))
    assert len(plan)==len(v.PHASES)
    return len(plan)

class TestTask(unittest.TestCase):
    def test_assets(self):
        self.assertGreater(assets(),0)
    def test_speed(self):
        q=v.commands().copy()
        q[1,0,0]=q[0,0,0]+.04
        with self.assertRaisesRegex(RuntimeError,'Joint speed'):
            v.validate_commands(q,v.EXPECTED_HOME,v.EXPECTED_BOUNDS)

def replay(path):
    t=v.read_trace(path)
    result=v.verify(t)
    print('PASS trace',v.TASK,result['substeps'],result['peak_rad_s'])
    def reject(name,bad,reason):
        try:v.verify(bad)
        except RuntimeError as e:
            if reason not in str(e):raise
            print('REJECT',name,str(e))
        else:raise AssertionError('Accepted counterexample '+name)
    reject('missing_step',dict(t,steps=t['steps'][1:]),'Trace coverage')
    joints=t['joints'].copy()
    joints[5,0,0]=t['bounds'][0,0,1]+.01
    reject('joint_limit',dict(t,joints=joints),'Measured joint overrun')
    c=t['contacts'].copy()
    rigid=next(i for i,pair in enumerate(t['pairs']) if pair[2]=='rigid')
    c[np.flatnonzero(c[:,1]==rigid)[0],3]=.501
    reject('hard_surface',dict(t,contacts=c),'Rigid penetration')
    del c,joints
    if v.TASK in ('proposal_39_handoff_dumbbell','lift_basket'):
        bad_ids=[i for i,(a,b,*_) in enumerate(t['pairs'])
                 if (a.startswith('left_') and b==v.BODIES[0]) or
                    (b.startswith('left_') and a==v.BODIES[0])]
        c=t['contacts']
        reject('no_left_load',dict(t,contacts=c[~np.isin(c[:,1],bad_ids)]),
               'ordered_handoff' if v.TASK.startswith('proposal') else 'separate_handle_load')
    elif v.TASK=='screwdriving':
        signals=t['aux'].copy();signals[:,0]=0.
        reject('ratchet_unlatched',dict(t,aux=signals),'engagement')
        poses=t['objects'].copy();poses[:,1,3:]=poses[0,1,3:]
        reject('screw_slips',dict(t,objects=poses),'turns')
    else:
        for i,key in ((0,'scan_trigger'),(1,'stamp_PASS'),(3,'stamp_PASS')):
            signals=t['aux'].copy();signals[:,i]=0.
            reject('skip_'+str(i),dict(t,aux=signals),key)
    print('PASS injections')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--trace',type=Path)
    args=parser.parse_args()
    tests=unittest.defaultTestLoader.loadTestsFromTestCase(TestTask)
    if not unittest.TextTestRunner(verbosity=2).run(tests).wasSuccessful():raise SystemExit(1)
    if args.trace:replay(args.trace)
