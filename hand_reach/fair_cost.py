"""First-passage mechanics, including endpoint energy and rectification timing.

Where a stroke reaches a specified height cleanly but later fails to stop, its
early-window measurements stay visible and are flagged separately. Work
comparisons in fair_summary remain restricted to strict completions.
"""
from types import SimpleNamespace
import argparse
import numpy as np
from rise_evidence import mechanical
from fair_summary import write_csv
import fair_push as F

def cost(m,case,branch,mode,source,mm):
    h=branch['heights'][str(mm)]
    if not h['arrival_clean']:return None
    a=source;t=a['t'];end=h['energy']['end_s'];qv=a['qvel']
    tr=SimpleNamespace(m=m,a=a,t=t,dt=F.DT,sc={'mass':30.})
    before=mechanical(tr,F.GATE);after=mechanical(tr,end)
    delta={k:after[k]-v for k,v in before.items()}
    top=np.searchsorted(t,end,side='left')
    assert 0<top<len(t)
    dt=np.diff(t[:top+1]);dt[-1]=end-t[top-1]
    vel=.5*(qv[1:top+1,6:35]+qv[:top,6:35])
    tau=a['tau'][:top]
    incremental=tau*vel*dt[:,None]
    per_servo=np.maximum(incremental,0.).sum(axis=0)
    positive=per_servo.sum()
    assert abs(positive-h['energy']['groups']['all']['positive_J'])<1.e-7
    stone=delta['stone_potential_J']
    assert abs(stone-mm*.001*30.*np.linalg.norm(m.opt.gravity))<1.e-6
    groups=dict(shoulder=F.C.IDX,elbow=[18,25],wrist=[19,20,21,26,27,28],
        pitch_yaw=[20,21,27,28],arm=list(range(15,29)),waist=[12,13,14],leg=list(range(12)),body=list(range(29)))
    v=dict(trial=F.rid(case['policy'],case['lead_ms'],case['cap_Nm']),mode=mode,cap_Nm=case['cap_Nm'],
        lead_ms=case['lead_ms'],policy=case['policy'],strict_held_500=branch['strict'],status=branch['status'],
        rise_mm=mm,seconds=float(end-F.GATE),positive_J=float(positive),negative_J=float(np.minimum(incremental,0.).sum()),
        net_J=float(incremental.sum()),stone_J=stone,robot_potential_J=delta['potential_J']-stone,
        system_kinetic_J=delta['kinetic_J'],peak_v_arm_rads=float(abs(vel[:,15:]).max()),
        end_v_ball_mps=float(np.interp(end,t,qv[:,35])),after_clip_pct=branch['post_event_clip_pct'])
    # Midpoint proxy for viscous damping in the specified MuJoCo model.
    # The integrator is implicitfast. This continuous-time estimate does not
    # account for discrete integration, constraint work or dry friction.
    dissipated=dt@(vel**2)*m.dof_damping[6:35]
    for name,keys in groups.items():
        v[name+'_J']=float(per_servo[keys].sum())
        v[name+'_viscous_J']=float(dissipated[keys].sum())
        v[name+'_travel_rad']=float(dt@np.sum(abs(vel[:,keys]),axis=1))
        v[name+'_sq_Nm2s']=float(dt@(tau[:,keys]**2).sum(axis=1))
        v[name+'_peak_Nm']=float(abs(tau[:,keys]).max())
    v['mechanical_gain_J']=float(delta['kinetic_J']+delta['potential_J'])
    v['other_net_J']=float(v['net_J']-v['mechanical_gain_J']-v['body_viscous_J'])
    for lag in (5,10,25,50):
        chunks=np.add.reduceat(incremental,np.arange(0,top,lag),axis=0)
        v['per_'+str(lag*2)+'ms_J']=float(np.maximum(chunks,0.).sum())
    return v

def run(partial=False):
    m=F.C.mj.MjModel.from_xml_path(str(F.C.ROOT_OUT/(F.C.DEFAULTS[1]+'.xml')))
    rows=[]
    for p in sorted(F.ROOT.glob('*_d????_c??.json')):
        packet=F.read(p)
        for mode,br in packet['branches'].items():
            if not partial:assert F.read(F.ROOT/'checks'/p.name)['ok']
            if not any(x['arrival_clean'] for x in br['heights'].values()):continue
            with np.load(F.trace(p,mode)) as archive:
                a={k:archive[k] for k in ('t','qpos','qvel','tau')}
            for mm in F.HEIGHTS:
                result=cost(m,packet,br,mode,a,mm)
                if result:rows.append(result)
    tag='cost_partial' if partial else 'cost'
    F.dump(F.ROOT/(tag+'.json'),rows);write_csv(F.ROOT/(tag+'.csv'),rows)
    print('Complete and partial clean endpoints',len(rows),'strict',sum(r['strict_held_500'] for r in rows),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--partial',action='store_true')
    run(ap.parse_args().partial)
