"""Control for early-angle trials, on the exact same physical model.

The no-chest condition preserves the onset rule, speed ramp, stance cadence
and lateral feedback, with arm-pushing endpoint postures instead of leaning
into the ball. All comparisons are conditioned on the achieved progress.
"""
from bend_motion import *

def no_chest(source):
    raw=json.loads((ROOT_OUT/(source+'.json')).read_text(encoding='utf8'))
    name=source+'_hands'
    p=Transition(**raw['transition'])
    c=replace(BendRule(**raw['rule']),only_hands=True)
    plan=ramp.RampPlan(**raw['plan'])
    grade=terrain.Grade(**raw['grade'])
    cfg=(Scene(**raw['scene']),Pad(**raw['pad']),p)
    A,summary=trial_bend(name,p,c,raw['switch_source'],short=False,save=True,recipe=(plan,grade,cfg))
    with np.load(ROOT_OUT/(source+'.npz')) as b:
        j=round(raw['summary']['trigger']['trigger_s']/cfg[0].dt)
        errors={key:float(abs(A[key][:j]-b[key][:j]).max()) for key in ('qpos','qvel','N','ctrl')}
        print('prefix',errors,flush=True)
        assert max(errors.values())<1e-7
    assert (ROOT_OUT/(source+'.xml')).read_bytes()==(ROOT_OUT/(name+'.xml')).read_bytes()
    return summary

if __name__=='__main__':
    for src in sys.argv[1:]:print(no_chest(src),flush=True)
