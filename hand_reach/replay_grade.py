"""Recompute a fixed-gravity hand/chest run from its small JSON recipe.

Only the parameters in the recipe are consumed. Neither the original trace
nor the development checkpoint is used by the controller. If the original
trace is present, compare the reconstructed arrays after the simulation.
"""
from grade_driver import *
import hashlib

def parameters(name):
    path=ROOT_OUT/(name+'.json')
    if not path.is_file():path=Path(__file__).resolve().parent/'recipes'/(name+'.json')
    content=json.loads(path.read_text(encoding='utf8'))
    p=Transition(**content['transition'])
    c=Rule(**content['rule'])
    plan=ramp.RampPlan(**content['plan'])
    g=terrain.Grade(**content['grade'])
    sc=Scene(**content['scene']);o=Pad(**content['pad'])
    return p,c,plan,g,(sc,o,p)

def reproduce(name='ramp_chest_15b',label=None):
    label=label or 'rerun_'+name
    if name==label:raise ValueError('Keep the reference files intact')
    p,c,plan,g,map_config=parameters(name)
    ROOT_OUT.mkdir(exist_ok=True,parents=True)
    A,r=drive(label,p,c,short=False,save=True,log=0,plan=plan,grade=g,config=map_config)
    print('Gate decision',r['trigger'])
    print('qpos SHA-256',hashlib.sha256(A['qpos'].tobytes()).hexdigest())
    old=ROOT_OUT/(name+'.npz')
    if old.exists():
        with np.load(old) as ref:
            err={k:float(np.max(abs(A[k]-ref[k]))) if A[k].shape==ref[k].shape else float('inf')
                for k in ('qpos','qvel','ctrl','N','tau','reading')}
            print('Peak absolute errors',err)
            if max(err.values())>1e-6:
                print('WARNING: not identical to the original trajectory. Check the regenerated metrics.')
    return A,r

if __name__=='__main__':reproduce(*sys.argv[1:])
