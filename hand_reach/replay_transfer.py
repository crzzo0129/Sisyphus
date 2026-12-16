"""Replay the complete hand/chest controller from a frozen JSON recipe.

The JSON contains the full scene, gait, gains, pads and transfer settings.
No state trace, cache, network or training checkpoint is required. When an
original trace is also available compare every 2 ms state, control and load.
"""
from bridge import *

def load_recipe(name):
    path=OUT/'transfer'/(name+'.json')
    if not path.exists():path=Path(__file__).resolve().parent/'recipes'/(name+'.json')
    data=json.loads(path.read_text(encoding='utf8'))
    return (Scene(**data['scene']),Walk(**data['gait']),Gains(**data['gains']),Pad(**data['pad'])),Transition(**data['transition'])

def replay_motion(name='hand_chest_12',label=None):
    cases,p=load_recipe(name)
    label=label or 'rerun_'+name
    if name==label:raise ValueError('Keep the original data untouched.')
    (OUT/'transfer').mkdir(exist_ok=True,parents=True)
    A,r=trial(label,p,fast=False,report=0,save=True,cases=cases)
    source=OUT/'transfer'/(name+'.npz')
    if source.is_file():
        with np.load(source) as sample:
            errors={k:float(abs(A[k]-sample[k]).max()) if A[k].shape==sample[k].shape else float('inf')
                for k in ('qpos','qvel','ctrl','N','tau')}
            print('Peak absolute differences',errors)
            if max(errors.values())>1e-6:
                print('WARNING: not identical to the reference trace. See generated JSON for actual metrics.')
    return A,r

if __name__=='__main__':
    replay_motion(*sys.argv[1:])
