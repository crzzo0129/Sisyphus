"""A same-world comparison over complete equal-phase cycles at peak grade."""
from relay_verify import open_case
from relay_full import OUT,get
import numpy as np
import json,hashlib,argparse

def row(tag,start,stop):
    m,s,cfg,meta,x=open_case(tag)
    a=np.load(OUT/(tag+'_audit.npz'));audit=get(tag,'_validated')
    if not audit['passed'] or audit['hashes']['qpos']!=meta['qhash']:raise ValueError('Invalid or unverified case.')
    dt=cfg.dt;i=round(start/dt);j=round(stop/dt);k=slice(i,j)
    assert abs(x['t'][i]-start)<1.e-9 and abs(x['t'][j]-stop)<1.e-9
    q=x['qpos'];v=x['qvel']
    torque=a['actuator_torque'][k];dq=np.diff(q[i:j+1,7:36],axis=0)
    limb={
        'shoulders':[15,16,17,22,23,24],
        'elbows':[18,25],
        'all_wrists':[19,20,21,26,27,28],
        'wrist_pitch_yaw':[20,21,27,28],
        'arms':list(range(15,29)),
        'torso':[12,13,14],
        'legs':list(range(12)),
        'all':list(range(29))}
    summary={}
    for label,ids in limb.items():
        tau=torque[:,ids]
        ratio=np.maximum(tau/m.jnt_actfrcrange[1+np.asarray(ids),1],
                         tau/m.jnt_actfrcrange[1+np.asarray(ids),0])
        work=tau*dq[:,ids]
        summary[label]=dict(peak_abs_Nm=float(abs(tau).max()),peak_fraction=float(ratio.max()),
            p95_abs_Nm=float(np.percentile(abs(tau),95.)),rms_Nm=float(np.sqrt(np.mean(tau**2))),
            positive_J=float(work[work>0.].sum()),negative_J=float(work[work<0.].sum()),
            absolute_J=float(abs(work).sum()),net_J=float(work.sum()))
    grade=a['grade_ball'][k]
    assert np.max(abs(grade-meta['hill']['high_deg']))<1.e-6
    g=np.deg2rad(grade-cfg.slope);T=np.column_stack([np.cos(g),np.zeros_like(g),np.sin(g)])
    gravity=-m.opt.gravity/np.linalg.norm(m.opt.gravity)
    rise=float((q[j,36:39]-q[i,36:39])@gravity)
    w0,b,c,d=q[k,39:43].T
    axis=np.column_stack((2*(b*c+w0*d),1-2*(b*b+d*d),2*(c*d-w0*b)))
    wrench=a['sphere_wrench'][k]
    trans=np.einsum('nkc,nc->nk',wrench[:,:,:3],T)
    moment=np.einsum('nkc,nc->nk',wrench[:,:,3:],axis)/cfg.R
    effort=trans+moment
    robot=effort[:,0]+effort[:,1]+effort[:,4]
    palm=a['hand_N'][k];chest=a['chest_N'][k]
    support=palm.sum(axis=1)+chest
    foot=a['ground_N'][k,:2];sole=a['sum_force_times_slip'][k,:2]
    actual_velocity=.5*(v[k,35:41]+v[i+1:j+1,35:41])
    power=np.einsum('nkj,nj->nk',wrench,actual_velocity)
    works=power.sum(axis=0)*dt
    fmt=lambda x:dict(left=float(x[0]),right=float(x[1]),floor=float(x[2]),other=float(x[3]),chest=float(x[4]))
    duration=stop-start
    z=np.logical_not(chest>10.)
    no_contact=np.diff(np.r_[0,z,0].astype(np.int32))
    gaps=np.flatnonzero(no_contact<0)-np.flatnonzero(no_contact>0)
    delta=x['pad_delta'] if 'pad_delta' in x else np.zeros_like(x['ctrl'])
    changed=abs(delta).max(axis=1)>1.e-8
    report=dict(trace=tag,qhash=meta['qhash'],start_s=start,stop_exclusive_s=stop,frames=j-i,
        duration_s=duration,grade_deg=float(grade.mean()),height_gain_m=rise,
        speed_m_s=float(np.mean(a['speed_ball'][k])),torso_angle_deg=np.percentile(a['torso_world_pitch'][k],[5,50,95]).tolist(),
        foot_min_N=float(foot.sum(axis=1).min()),foot_slip_mm_s=float(1000.*sole.sum()/foot.sum()),
        palm_slip_mm_s=float(1000.*a['hand_force_times_slip'][k].sum()/palm.sum()),
        chest_slip_mm_s=float(1000.*a['chest_slip_times_force'][k].sum()/chest.sum()) if chest.sum()>0. else None,
        minimum_contact_N=float(support.min()),mean_palm_N=float(palm.sum(axis=1).mean()),
        mean_chest_N=float(chest.mean()),chest_normal_fraction=float(chest.sum()/support.sum()),
        chest_10N_fraction=float((chest>10.).mean()),
        longest_chest_at_most_10N_ms=float(1.e3*dt*gaps.max(initial=0)),
        time_averaged_effort_N=fmt(effort.mean(axis=0)),
        mean_robot_effort_N=float(robot.mean()),chest_rolling_fraction=float(effort[:,4].sum()/robot.sum()),
        object_work_J=fmt(works),chest_work_fraction=float(works[4]/(works[0]+works[1]+works[4])),
        positive_joint_J_per_rise_m=summary['all']['positive_J']/rise,joint_metrics=summary,
        corrected_steps_whole=int(changed.sum()),corrected_steps_window=int(changed[k].sum()),
        max_position_correction_rad=float(abs(delta).max()),
        max_torque_correction_Nm=float(abs(delta*m.actuator_gainprm[:,0]).max()))
    return report

def compare(name,relay,control):
    a,b=get(relay),get(control)
    assert not a.get('palms_only',False) and b.get('palms_only',False)
    for key in ('relay','hill','scene','gravity','crossing','finish','recovery'):
        assert a[key]==b[key],key
    xml=(OUT/(relay+'_scene.xml')).read_bytes()
    assert xml==(OUT/(control+'_scene.xml')).read_bytes()
    cfg=a['relay'];g=a['gait'][0]
    origin=g['start']+.5*g['ramp'];T=2*g['step_t']
    first=origin+cfg['first']*T-.50
    cut=round(first/a['scene']['dt'])
    x=np.load(OUT/(relay+'.npz'));y=np.load(OUT/(control+'.npz'))
    keys=['qpos','qvel','ctrl','tau','pad_N','sole_metrics','chest_N']
    checks={k:bool(np.array_equal(x[k][:cut],y[k][:cut])) for k in keys}
    assert all(checks.values())
    assert np.array_equal(x['qpos'][cut],y['qpos'][cut])
    start=origin+T*(cfg['first']+cfg['close']+1)
    stop=origin+T*(cfg['back']-1)
    assert stop>start and abs((stop-start)/T-round((stop-start)/T))<1.e-6
    r=row(relay,start,stop);c=row(control,start,stop)
    changes={}
    for name_part in r['joint_metrics']:
        m1=r['joint_metrics'][name_part];m0=c['joint_metrics'][name_part]
        changes[name_part]={key:float(m1[key]/m0[key]-1.) for key in ('peak_abs_Nm','rms_Nm','positive_J','absolute_J') if m0[key]>0.}
    data=dict(before_s=first,same_history=checks,same_xml_hash=hashlib.sha256(xml).hexdigest(),
        window_definition='Complete cycles from one full cycle after planned docking to one full cycle before planned retreat. Phase matched. Neither load thresholds nor chosen forces select the endpoints.',
        cycles=round((stop-start)/T),relay=r,control=c,relative_change_relay_vs_control=changes,
        notes='Joint work uses actual signed motor torque times signed measured joint travel. It excludes thermal and electrical losses. Normal-impulse share, rolling effort share and object work share are distinct. This is a policy-level comparison on an identical physical model.')
    out=OUT/(name+'.json')
    if out.exists():raise FileExistsError(name)
    out.write_text(json.dumps(data,indent=2),encoding='utf8')
    print(name,checks,data['cycles'])
    for x in (r,c):print(x['trace'],x['height_gain_m'],x['speed_m_s'],x['chest_normal_fraction'],x['chest_rolling_fraction'])
    print(changes)
    return data

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('relay');p.add_argument('control')
    a=p.parse_args();compare(a.name,a.relay,a.control)
