"""Replay joint targets without a WBC and inspect raw MuJoCo contact frames.

Only the initial qpos/qvel and the positional servo input sequence are used.
All dynamic quantities are compared against the recorded rollout. Success of
this deterministic check says nothing about an open-loop physical replay.
"""
from walk_pad import *
import hashlib

def qtile(a,w,p):
    values=a.ravel()
    weights=w.ravel()
    ix=np.argsort(values)
    q=np.cumsum(weights[ix])
    return float(values[ix[np.searchsorted(q,p*q[-1])]])
def handoffs(v,dt,steady):
    F=v['pad_N'].sum(axis=2)
    stamps=[]
    prev=-1
    threshold=round(.030/dt)
    candidate=-1
    for i,(left,right) in enumerate(F):
        if not steady[i]:continue
        h=int(right>left)
        if max(left,right)<max(12.,.70*(left+right)):
            candidate=-1
            continue
        if h==prev:
            candidate=-1
            continue
        if candidate<0 or h!=candidate:
            candidate=h
            start=i
        if i-start+1>=threshold:
            if prev!=-1:
                stamps.append(float(v['t'][start]))
            prev=h
            candidate=-1
    return stamps
def replay(name,save=True):
    data=dict(np.load(OUT/(name+'.npz')))
    cfg=json.loads(str(data['meta']))
    sc,g,k,o=baseline(OUT/(name+'.json'))
    m=model(sc,o)
    q=data['qpos']; v=data['qvel']; ctrl=data['ctrl'];t=data['t']
    n=len(t)
    d=mj.MjData(m)
    d.qpos[:]=q[0]; d.qvel[:]=v[0];d.ctrl[:]=q[0,7:36]
    mj.mj_forward(m,d)
    cf=np.zeros(6)
    JP=np.zeros((3,m.nv))
    fids={m.geom(side+'_foot').id:i for i,side in enumerate(SIDES)}
    palm={m.geom(f'{s}_pad_{j}').id:(i,j) for i,s in enumerate(SIDES) for j in range(o.count)}
    floor=m.geom('floor').id
    ball=m.geom('ball').id
    stone=m.geom_bodyid[ball]
    tid=m.body('torso_link').id
    deviations=np.zeros((n,4))
    N=np.zeros((n,2,o.count))
    foot_N=np.zeros((n,2))
    slip=np.zeros((n,2))
    sphere_z=np.zeros(n)
    tilt=np.zeros(n)
    work=np.zeros((n,29))
    external=np.zeros(n)
    ball_vel=np.zeros((n,3)); ball_omega=np.zeros((n,3))
    ball_ground_force=np.zeros((n,3))
    other=np.zeros(n)
    positions=np.zeros((n,2,o.count,2))
    ids=[m.site(s+'_palm').id for s in SIDES]
    for i in range(n):
        deviations[i,0]=abs(d.qpos-q[i]).max()
        deviations[i,1]=abs(d.qvel-v[i]).max()
        mj.mj_forward(m,d)
        d.ctrl[:]=ctrl[i]
        R=d.xmat[tid].reshape(3,3)
        tilt[i]=np.rad2deg(math.atan2(R[0,2],R[2,2]))-sc.slope
        ball_vel[i]=d.qvel[35:38]
        ball_omega[i]=d.xmat[stone].reshape(3,3)@d.qvel[38:41]
        external[i]=max(abs(d.qfrc_applied).max(),abs(d.xfrc_applied).max())
        mj.mj_step(m,d)
        deviations[i,2]=abs(d.qfrc_actuator[6:35]-data['tau'][i]).max()
        work[i]=d.qfrc_actuator[6:35]*v[i,6:35]*sc.dt
        for ci,c in enumerate(d.contact):
            a,b=int(c.geom1),int(c.geom2)
            mj.mj_contactForce(m,d,ci,cf)
            if cf[0]<1e-8:continue
            if ball in (a,b):
                gid=b if a==ball else a
                if gid==floor:
                    sphere_z[i]+=cf[0]
                    ball_ground_force[i]+=(1. if b==ball else -1.)*(cf[:3]@c.frame.reshape(3,3))
                elif gid in palm:
                    hand,pt=palm[gid]
                    N[i,hand,pt]+=cf[0]
                    P=d.site_xpos[ids[hand]]
                    A=d.site_xmat[ids[hand]].reshape(3,3)
                    positions[i,hand,pt]=(c.pos-P)@A[:,1:]
                else:other[i]+=cf[0]
            elif floor in (a,b):
                gid=b if a==floor else a
                if gid not in fids:other[i]+=cf[0];continue
                hand=fids[gid]
                foot_N[i,hand]+=cf[0]
                mj.mj_jac(m,d,JP,None,c.pos,m.geom_bodyid[gid])
                slip[i,hand]+=cf[0]*np.linalg.norm((JP@v[i])[:2])
            else:other[i]+=cf[0]
        deviations[i,3]=abs(N[i]-data['pad_N'][i]).max()
    delay=.5*g.ramp+g.start
    stop=delay+2*g.step_t*g.stop_cycle if g.stop_cycle else t[-1]+1.
    steady=(t>=g.start+g.ramp)&(t<stop-.5*g.ramp)
    total=N.sum(axis=-1)
    weights=N/np.maximum(1e-9,total[:,:,None])
    center=np.sum(positions*weights[...,None],axis=2)
    dx=positions-center[:,:,None]
    C=(dx*weights[...,None]).swapaxes(-1,-2)@dx
    std=1000*np.sqrt(np.maximum(0.,np.linalg.eigvalsh(C)))
    three=(weights>=.10).sum(axis=-1)>=3
    wide=three&(std[:,:,0]>=8.)&(std[:,:,1]>=10.)
    med=three&(std[:,:,0]>=6.)
    single=weights.max(axis=-1)>.8
    center_ok=(np.abs(center[:,:,0])<=.019)&(np.abs(center[:,:,1])<=.0135)
    denom=np.maximum(1e-9,total)
    steady_w=steady[:,None]*total
    supported=total>10
    release=~supported.any(axis=1)
    pgap=(total.sum(axis=1)<10.)
    dr=np.ptp(q[:,36])
    first3=np.flatnonzero(q[:,36]-q[0,36]>=3.)
    displ=q[-1,36]-q[0,36]
    ball_slip=ball_vel[:,:2]-sc.R*np.column_stack((ball_omega[:,1],-ball_omega[:,0]))
    gI=sc.mass*((v[-1,35:38]-v[0,35:38])-sc.gravity*(t[-1]-t[0]))
    contact_integral=sc.dt*np.sum(ball_ground_force[:-1]-data['F'][:-1,2:].sum(axis=1),axis=0)
    weighted=lambda a,w:float(np.sum(a*w)/np.sum(w))
    pct=lambda a,w:100.*weighted(a,w)
    dt=sc.dt
    summary=dict(name=name,dt=dt,duration_s=n*dt,progress_m=float(displ),time_to_3m_s=float(t[first3[0]]) if len(first3) else None,
        v_end_max_mps=float(np.max(abs(ball_vel[t>=t[-1]-.5,0]))),peak_back_mm=1000*float(np.max(np.maximum.accumulate(q[:,36])-q[:,36])),
        peak_y_mm=1000*float(np.max(abs(q[:,37]))),torso_pitch_world_p5_med_p95=np.percentile(tilt[steady],[5,50,95]).tolist(),
        x_ball_ground_slip_p95_mps=float(np.percentile(np.linalg.norm(ball_slip[steady],axis=1),95)),
        foot_slip_mps=float(slip.sum()/foot_N.sum()),foot_floor_min_N=float(np.min(foot_N.sum(axis=1))),
        ball_floor_min_N=float(sphere_z.min()),ball_floor_max_height_mm=1000*float(q[:,38].max()-sc.R),
        hand_peak_N=float(total.max()),peak_pad_N=float(N.max()),hand_mean_x_N=float(np.mean(-data['F'][steady,2:,0].sum(axis=1))),
        min_total_hand_N=float(total.sum(axis=1).min()),gap_max_ms=1000*dt*float(longest(release)),
        gap_sum_ms=1000*dt*int(release.sum()),combined_below10N_ms=1000*dt*int(pgap.sum()),both_active_pct=100*float(supported[steady].all(axis=1).mean()),
        handoff_s=handoffs(data,dt,steady),single_pct=pct(single,total),motion_single_pct=pct(single,steady_w),
        motion_wide8_pct=pct(wide,steady_w),motion_wide6_pct=pct(med,steady_w),motion_centered_pct=pct(center_ok,steady_w),
        full_wide8_pct=pct(wide,total),full_wide6_pct=pct(med,total),motion_eff_sites=weighted(1/np.maximum(1e-9,(weights*weights).sum(axis=-1)),steady_w),
        motion_sigma_minor_mm=weighted(std[:,:,0],steady_w),motion_sigma_major_mm=weighted(std[:,:,1],steady_w),
        motion_wide8_loaded_pct=100*float(np.mean(wide[(total>15)&steady[:,None]])),motion_palm_slip_mps=weighted(data['slip'],steady_w),
        motion_angle_deg=weighted(data['angle'],steady_w),motion_angle_p95_deg=qtile(data['angle'],steady_w,.95),
        total_slip_mps=weighted(data['slip'],total),peak_other_N=float(other.max()),external_peak=float(external.max()),
        joint_limit_margin_rad=float(data['margin'].min()),arm_peak_Nm=float(data['arm_Nm'].max()),wrist_peak_Nm=float(data['wrist_Nm'].max()),
        arm_saturated_pct=100*float(data['sat'].mean()),max_joint_speed_rad_s=float(abs(v[:,6:35]).max()),
        actuator_positive_work_J=float(np.clip(work,0,None).sum()),actuator_negative_work_J=float(np.clip(work,None,0).sum()),
        delta_ball_potential_J=float(-sc.mass*sc.gravity@(q[-1,36:39]-q[0,36:39])),
        replay_max_abs_qpos_qvel_tau_N=np.max(deviations,axis=0).tolist(),ball_linear_impulse_residual_Ns=(gI-contact_integral).tolist(),
        ctrl_limit_margin_rad=float(np.min(np.minimum(ctrl-m.actuator_ctrlrange[:,0],m.actuator_ctrlrange[:,1]-ctrl))),
        model_sha256=hashlib.sha256(pad_xml(sc,o).encode()).hexdigest(),mujoco=mj.__version__)
    summary['motion_handoffs']=len(summary['handoff_s'])
    checks=dict(replay=max(summary['replay_max_abs_qpos_qvel_tau_N'])<1.e-6,
        net_impulse=max(abs(gI-contact_integral))<1.e-4,
        no_assist=summary['external_peak']==0.,
        no_unintended_contact=summary['peak_other_N']<.01,
        joint_limits=summary['joint_limit_margin_rad']>=0.,ctrl_limits=summary['ctrl_limit_margin_rad']>=-1.e-6)
    summary['checks']={k:bool(v) for k,v in checks.items()}
    if save:
        (OUT/(name+'.xml')).write_text(pad_xml(sc,o),encoding='utf8')
        (OUT/(name+'_audit.json')).write_text(json.dumps(summary,indent=2),encoding='utf8')
        np.savez_compressed(OUT/(name+'_audit.npz'),t=t,N=N,center=center,std=std,wide=wide,steady=steady,
             foot_N=foot_N,slip=slip,ball_floor_N=sphere_z,ball_slip=ball_slip,tilt=tilt,replay=deviations)
    return summary

if __name__=='__main__':
    for name in sys.argv[1:]:
        r=replay(name)
        print(name,r['checks'],r['replay_max_abs_qpos_qvel_tau_N'],r['ball_linear_impulse_residual_Ns'])
