"""Compare the positive actuator work over matched stone height increments.

The early switches happen inside the curvature transition. Projecting a
curved track onto its final tangent gives a convenient progress measure but
not exactly the same potential-energy gain. Here comparison endpoints are
first passages at equal stone height, relative to the common gate state.
Power integrates actual joint torque times midpoint velocity, positive
parts per servo. Include changes in non-stone potential and total kinetic
energy to expose different terminal robot postures or velocities.
"""
from compare_transfer import Trace,folder,mj,np,json,read
from caps_metrics import periods
from pathlib import Path
import argparse,csv
BASE=dict(plateau=('grade_hands_15','ramp_chest_15b'),
          early_deg16=('early_deg16_hands_actual','early_deg16_actual'),
          early_m32=('early_m32_hands_actual','early_m32_actual'))
INCREMENTS_MM=(100,200,300,350,400,500,600)
KINDS=('hands','hybrid')
DEST=folder.parent/'rise'

def mechanical(T,t):
    m=T.m
    d=mj.MjData(m)
    i=max(0,min(len(T.t)-2,np.searchsorted(T.t,t,side='right')-1))
    f=np.clip((t-T.t[i])/T.dt,0.,1.)
    for field in ('qpos','qvel'):
        x=T.a[field]
        getattr(d,field)[:]=(1.-f)*x[i]+f*x[i+1]
    mj.mj_normalizeQuat(m,d.qpos)
    mj.mj_forward(m,d)
    mv=np.zeros(m.nv)
    mj.mj_mulM(m,d,mv,d.qvel)
    return dict(potential_J=float(-m.body_mass@(d.xipos@m.opt.gravity)),
        stone_potential_J=float(-T.sc['mass']*d.qpos[36:39]@m.opt.gravity),
        kinetic_J=float(.5*d.qvel@mv))

def details(T):
    N=T.a['N']
    torque=T.meta.get('torque_replay',{})
    return dict(name=T.name,gate=T.meta['summary']['trigger'],
        checks=T.check['checks'],replay_peak=T.check['replay_peak'],
        min_joint_margin_rad=T.check['min_joint_margin_rad'],
        min_torque_margin_Nm=T.check['min_torque_margin_Nm'],
        min_cmd_margin=T.check['min_cmd_margin'],peak_other_N=T.check['other_peak_N'],
        x_m=T.check['total_m'],height_m=T.check['height_m'],
        first_chest_s=T.check['touch_s'],after_chest_m=T.check['after_m'],
        max_rollback_mm=T.check['max_rollback_mm'],
        max_y_mm=T.check['max_y_mm'],torque=torque,
        upper=periods(T.t,N[:,:3].sum(axis=1)),feet=periods(T.t,N[:,3:5].sum(axis=1)),
        ground=periods(T.t,N[:,5]))

def equal(T,t0,h):
    h0=np.interp(t0,T.t,T.s)
    if T.s.max()-h0<h:return None
    end=T.when(t0,h)
    z=T.window(t0,end)
    before=mechanical(T,t0);after=mechanical(T,end)
    diff={k:after[k]-v for k,v in before.items()}
    potential=diff['stone_potential_J']
    assert abs(potential-np.linalg.norm(T.m.opt.gravity)*T.sc['mass']*h)<1.e-7
    get=lambda field:float(z['groups']['all'][field])
    r=dict(start=t0,end=end,seconds=end-t0,target_rise_m=h,
        stone_J=potential,robot_potential_change_J=diff['potential_J']-potential,
        system_kinetic_change_J=diff['kinetic_J'],positive_J=get('positive_J'),
        left_positive_J=get('positive_J_left'),right_positive_J=get('positive_J_right'),
        negative_J=get('negative_J'),net_J=get('net_J'),
        peak_shoulder_Nm=z['groups']['shoulder']['peak_Nm'],
        shoulder_integral_Nm2s=z['groups']['shoulder']['integral_sq_Nm2s'],
        peak_elbow_Nm=z['groups']['elbow']['peak_Nm'],
        peak_wrist_pitch_yaw_Nm=z['groups']['wrist_pitch_yaw']['peak_Nm'],
        arm_J=z['groups']['arms']['positive_J'],leg_J=z['groups']['legs']['positive_J'],
        waist_J=z['groups']['waist']['positive_J'],
        foot_slip_mps=z['feet']['weighted_slip_mps'],
        chest_normal_pct=z['chest_normal_pct'])
    return r

def study(name,pair):
    A,B=[Trace(n) for n in pair]
    assert A.xml==B.xml and A.meta['summary']['trigger']==B.meta['summary']['trigger']
    t0=B.meta['summary']['trigger']['trigger_s']
    i=round(t0/B.dt)
    for key in ('qpos','qvel','ctrl','tau','N'):
        assert np.array_equal(A.a[key][:i],B.a[key][:i]),key
    assert np.array_equal(A.a['qpos'][i],B.a['qpos'][i]) and np.array_equal(A.a['qvel'][i],B.a['qvel'][i])
    for T in (A,B):
        T.s=-(T.a['qpos'][:,36:39]@T.m.opt.gravity)/np.linalg.norm(T.m.opt.gravity)
    out=dict(xml_sha256=B.xml_hash,gate_s=t0,rise_above_origin_at_gate_m=float(B.s[i]-B.s[0]),
        analysis={k:details(T) for k,T in zip(KINDS,(A,B))},heights={})
    rows=[]
    for mm in INCREMENTS_MM:
        pair={k:equal(T,t0,mm/1000.) for k,T in zip(KINDS,(A,B))}
        if any(v is None for v in pair.values()):continue
        for kind,r in pair.items():rows.append(dict(case=name,mode=kind,rise_mm=mm,**r))
        a,b=pair.values()
        pair['positive_change_pct']=100.*(b['positive_J']/a['positive_J']-1.)
        pair['shoulder_sq_change_pct']=100.*(b['shoulder_integral_Nm2s']/a['shoulder_integral_Nm2s']-1.)
        pair['duration_change_pct']=100.*(b['seconds']/a['seconds']-1.)
        out['heights'][mm]=pair
        print(name,mm,'mm  %.2f vs %.2f J   %+.2f%%   shoulder I^2 %+.2f%%  time %+.2f%%'%(
            a['positive_J'],b['positive_J'],pair['positive_change_pct'],
            pair['shoulder_sq_change_pct'],pair['duration_change_pct']),flush=True)
    for k,a in out['analysis'].items():
        print(name,k,'foot ms',a['feet']['under_10_N_ms'],'upper ms',a['upper']['under_10_N_ms'],flush=True)
    return out,rows

def run(names,tag):
    DEST.mkdir(exist_ok=True)
    config={n:BASE.get(n,(n+'_hands_actual',n+'_actual')) for n in names}
    cases={};rows=[]
    for k,v in config.items():
        cases[k],table=study(k,v);rows.extend(table)
    output=dict(definition='First passage of the specified stone gravitational height above the common trigger state. '
        'All positive mechanical work is summed per joint, actual torques times midpoint velocity. '
        'The terminal robot state and elapsed time are not constrained to coincide.',
        planned_mm=list(INCREMENTS_MM),cases=cases)
    (DEST/(tag+'.json')).write_text(json.dumps(output,indent=2,allow_nan=False),encoding='utf8')
    with (DEST/(tag+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader();writer.writerows(rows)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('names',nargs='*',default=list(BASE))
    ap.add_argument('--tag',default='equal_height')
    a=ap.parse_args()
    run(a.names,a.tag)
