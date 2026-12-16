"""Paired nominal or one-parameter physical sensitivity reruns.

The approach and arm-only controllers receive the same scene information;
no learned policy is assumed. The JSON for each mode can also be rerun
separately with replay_grade.py, independent of this driver.
"""
from grade_controls import only_hands
from replay_grade import *

def pair(tag,base='ramp_chest_15b',mass=None,angle=None,mu=None):
    pc,c,plan,g,(sc,o,_)=parameters(base)
    p=pc
    if mass is not None:sc=replace(sc,mass=mass)
    if angle is not None:g=replace(g,final_deg=angle)
    if mu is not None:sc=replace(sc,mu_palm=mu)
    hybrid_name=tag+'_hybrid'
    hands_name=tag+'_hands'
    _,A=drive(hybrid_name,p,c,short=False,save=True,log=0,plan=plan,grade=g,config=(sc,o,p))
    report=dict(tag=tag,base=base,mass=sc.mass,angle=g.final_deg,mu=sc.mu_palm,hybrid=A)
    if A['trigger']:
        _,B=only_hands(hybrid_name,hands_name)
        report['hands']=B
        report['same_xml']=bool((ROOT_OUT/(hybrid_name+'.xml')).read_bytes()==(ROOT_OUT/(hands_name+'.xml')).read_bytes())
        with np.load(ROOT_OUT/(hybrid_name+'.npz')) as arm,np.load(ROOT_OUT/(hands_name+'.npz')) as palm:
            j=round(A['trigger']['trigger_s']/sc.dt)
            report['pre_gate_delta']=float(np.max(abs(arm['qpos'][:j]-palm['qpos'][:j])))
    else:report['hands']=None
    path=ROOT_OUT/(tag+'_pair_run.json')
    path.write_text(json.dumps(report,indent=2),encoding='utf8')
    print('Saved',path,flush=True)
    return report

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('--base',default='ramp_chest_15b')
    for k in ('mass','mu','angle'):ap.add_argument('--'+k,type=float)
    print(pair(**vars(ap.parse_args())))
