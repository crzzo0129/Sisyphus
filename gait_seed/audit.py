"""Audit the contact solver's physical substeps. No action generation or clipping."""
from scene import *
import json,sys,time
from dataclasses import asdict

def percentile(a, w, p):
    mask = w>0
    if not np.any(mask): return np.nan
    a,w=a[mask],w[mask]
    o=np.argsort(a); x=np.cumsum(w[o])
    return float(a[o[np.searchsorted(x,p*x[-1])]])

def duration_max(mask,dt):
    borders=np.diff(np.r_[False,mask,False].astype(int))
    start=np.flatnonzero(borders==1);end=np.flatnonzero(borders==-1)
    return float(np.max(end-start,initial=0)*dt)

def audit(name='d25',cfg=None,*,model=None,surface=None):
    s=dict(np.load(OUT/f'{name}.npz'))
    if cfg is None:
        cfg=Scene(**json.loads(str(s['meta']))['scene']) if 'meta' in s else Scene(self_collision=name=='clean_try')
    m=make(cfg) if model is None else model;d=mj.MjData(m)
    q,v,ctrl=s['qpos'],s['qvel'],s['ctrl']
    n=len(q);dt=cfg.dt
    # Position, force and torque under every independently solved pad element.
    # Pad indexing lives in scene.py, YZ offsets in mm.
    cells=sum(m.geom(j).name.startswith('left_pad_') for j in range(m.ngeom))
    counts=np.zeros((n,2,cells)); pos=np.zeros((n,2,cells,2))
    angle=np.zeros((n,2)); feet=np.zeros((n,2,3)); slips=np.zeros((n,2))
    press=np.zeros((n,2)); force=np.zeros((n,2,3));sliding=np.zeros((n,2))
    work=np.zeros(n);other=np.zeros(n);peak=np.zeros(n)
    xpose=np.zeros((n,4,3)); tau=np.zeros((n,29)); torso=np.zeros(n)
    shaft=np.zeros((n,2,3))
    step_err=np.zeros((n,2))
    ball_floor_slip=np.zeros(n)
    ball_floor_N=np.zeros(n)
    ball_rate=np.zeros((n,3)); depth=np.zeros((n,3))
    ball=m.geom('ball').id; floor=m.geom('floor').id
    ground={floor}
    if surface is not None:
        from terrain import floor_names
        ground={m.geom(label).id for label in floor_names(surface)}
    foot_ids={m.geom(side+'_foot').id:i for i,side in enumerate(SIDES)}
    pad_ids={m.geom(f'{side}_pad_{j}').id:(i,j) for i,side in enumerate(SIDES) for j in range(cells)}
    side_ids=[m.site(side+'_palm').id for side in SIDES]
    sole_ids=[m.site(side+'_sole').id for side in SIDES]
    torso_id=m.body('torso_link').id
    JP=np.empty((3,m.nv)); cf=np.empty(6)
    d.ctrl[:]=q[0,7:36]
    for i in range(n):
        d.qpos[:]=q[i]; d.qvel[:]=v[i]
        mj.mj_forward(m,d)
        d.ctrl[:]=ctrl[i]
        mj.mj_forward(m,d)
        tau[i]=d.qfrc_actuator[6:35]
        ball_rate[i]=d.xmat[m.geom_bodyid[ball]].reshape(3,3)@v[i,38:41]
        tr=d.xmat[torso_id].reshape(3,3)
        torso[i]=np.rad2deg(np.arctan2(tr[0,2],tr[2,2]))-cfg.slope
        for j in range(2):
            p=d.site_xpos[side_ids[j]]
            R=d.site_xmat[side_ids[j]].reshape(3,3)
            xpose[i,j]=d.site_xpos[sole_ids[j]]
            xpose[i,j+2]=p;shaft[i,j]=R[:,0]
            z=q[i,36:39]-p; z/=np.linalg.norm(z)
            angle[i,j]=np.rad2deg(np.arccos(np.clip(R[:,0]@z,-1.,1.)))
        for k,a in enumerate(d.contact):
            g1,g2=int(a.geom1),int(a.geom2)
            mj.mj_contactForce(m,d,k,cf)
            if cf[0] < 1e-8: continue
            if (g1==ball and g2 in ground) or (g1 in ground and g2==ball):
                ball_floor_N[i]+=cf[0]
                mj.mj_jac(m,d,JP,None,a.pos,m.geom_bodyid[ball])
                if surface is None:
                    ball_floor_slip[i]=np.linalg.norm((JP@d.qvel)[:2])
                else:
                    ball_floor_slip[i]+=cf[0]*np.linalg.norm((a.frame.reshape(3,3)@(JP@d.qvel))[1:])
                depth[i,0]=max(depth[i,0],-a.dist)
                continue
            frame=a.frame.reshape(3,3)
            F=frame.T@cf[:3]
            if g1 in pad_ids and g2==ball or g1==ball and g2 in pad_ids:
                pad=g1 if g1 in pad_ids else g2
                F*= -1 if pad==g1 else 1
                j,idx=pad_ids[pad]
                counts[i,j,idx]+=cf[0]
                depth[i,1]=max(depth[i,1],-a.dist)
                force[i,j]+=F
                R=d.site_xmat[side_ids[j]].reshape(3,3)
                pos[i,j,idx]=(R.T@(a.pos-xpose[i,2+j]))[1:]
                mj.mj_jac(m,d,JP,None,a.pos,m.geom_bodyid[pad])
                va=JP@d.qvel
                mj.mj_jac(m,d,JP,None,a.pos,m.geom_bodyid[ball])
                dv=frame@(va-JP@d.qvel)
                sliding[i,j]+=cf[0]*np.linalg.norm(dv[1:])
                work[i]-=(frame@F)[1:]@dv[1:]
            elif g1 in foot_ids and g2 in ground or g1 in ground and g2 in foot_ids:
                foot=g1 if g1 in foot_ids else g2
                j=foot_ids[foot]
                feet[i,j]+=F*(-1 if foot==g1 else 1)
                mj.mj_jac(m,d,JP,None,a.pos,m.geom_bodyid[foot])
                if surface is None:
                    slips[i,j]+=cf[0]*np.linalg.norm((JP@d.qvel)[:2])
                else:
                    slips[i,j]+=cf[0]*np.linalg.norm((a.frame.reshape(3,3)@(JP@d.qvel))[1:])
                press[i,j]+=cf[0]
                depth[i,2]=max(depth[i,2],-a.dist)
            else:
                other[i]+=cf[0]
            peak[i]=max(peak[i],-a.dist)
        mj.mj_step(m,d)
        if i<n-1:
            step_err[i]=[np.max(abs(d.qpos-q[i+1])),np.max(abs(d.qvel-v[i+1]))]
    if surface is not None:
        ball_floor_slip/=np.maximum(1.e-8,ball_floor_N)
    N=counts.sum(axis=2)
    w=counts/np.maximum(1e-9,N[:,:,None])
    loaded=N>15.
    hand_support=N>10.
    cop=np.sum(pos*w[:,:,:,None],axis=2)
    du=pos-cop[:,:,None,:]
    cov=np.einsum('...p,...pi,...pj->...ij',w,du,du)
    spread=np.sqrt(np.maximum(0,np.linalg.eigvalsh(cov)))
    wide=((w>=.10).sum(axis=2)>=3)&(spread[:,:,0]>=.006)
    xforce=-force[:,:,0]
    fcs=np.sum(force[:,:,0],axis=1); fz=feet[:,:,2]
    norm=np.sum(N)
    tilt=percentile(angle,N,.5)
    progress=d.qpos[36]-q[0,36]
    times=s["t"]
    fx=xforce*(xforce>0)
    side=np.where(xforce[:,0]>xforce[:,1],0,1)
    # Handoff = loading the alternate palm after a phase with >70% impulse
    # share. Require 30ms persistence for robustly separating events.
    threshold=round(.03/dt)
    counts_switches=0;last=-1
    lastend=-1; candidate=None; successes=0; overlaps=[]
    for t in range(n):
        j=side[t]
        if fx[t,j]<max(.70*np.sum(fx[t]),12):candidate=None;continue
        if candidate is None or candidate[0]!=j:
            candidate=j,t
        if t-candidate[1]+1>=threshold and j!=last:
            if last>=0:
                counts_switches+=1
                both=hand_support[max(0,lastend):t+1].all(axis=1)
                if np.any(both):successes+=1
                overlaps.append(float(np.sum(both)*dt))
            last=j;lastend=t
    limit=m.jnt_actfrcrange[1:30,1]
    hp=q[:,7:36]
    bounds=m.jnt_range[1:30]
    pos_violation=np.maximum(hp-bounds[None,:,1],bounds[None,:,0]-hp)
    power=tau*v[:,6:35]
    dY=d.qpos[38]-q[0,38]
    gain=cfg.mass*9.81*(np.sin(np.deg2rad(cfg.slope))*progress+np.cos(np.deg2rad(cfg.slope))*dY)
    norm_floor=np.maximum(1.e-8,ball_floor_N.sum())
    r=dict(scene=asdict(cfg),duration_s=n*dt,progress_m=float(progress),time_to_3m_s=float(np.min(times[q[:,36]-q[0,36]>=3],initial=np.inf)),
           max_abs_y_m=float(np.max(abs(q[:,37]))),peak_rollback_m=float(np.max(np.maximum.accumulate(q[:,36])-q[:,36])),
           minimum_pelvis_m=float(np.min(q[:,2])),peak_contact_depth_mm=float(1000*max(peak)),other_normal_peak_N=float(max(other)),
           torso_pitch_world_deg=np.percentile(torso,[5,50,95]).tolist(),
           palm_net_uphill_Ns=(np.sum(xforce,axis=0)*dt).tolist(),
           palm_axis_force_weighted_deg=[tilt,percentile(angle,N,.95)],
           palm_force_with_3_active_fraction=float(np.sum(N*((counts>.5).sum(axis=2)>=3))/norm),
           palm_force_with_3_major_non_collinear_fraction=float(np.sum(N*wide)/norm),
           palm_loaded_time_with_3_major_non_collinear_fraction=float(np.sum(loaded&wide)/np.sum(loaded)),
           palm_rms_minor_major_mm=[1000*percentile(spread[:,:,j],N,.50) for j in (0,1)],
           palm_center_mm=[1000*percentile(abs(cop[:,:,j]),N,.5) for j in (0,1)],
           palm_at_outer_edge_fraction=float(np.sum(N*((abs(cop[:,:,0])>.035)|(abs(cop[:,:,1])>.023)))/norm),
           palm_mean_slip_mps=float(np.sum(sliding)/norm),
           palm_diss_J=float(np.sum(work)*dt),
           no_hand_fraction=float(np.mean(~hand_support.any(axis=1))),
           max_no_hand_s=duration_max(~hand_support.any(axis=1),dt),
           confirmed_handoffs=counts_switches,handoffs_with_both_loaded=successes,
           overlap_s_median=float(np.median(overlaps)) if overlaps else None,
           peak_palm_normal_N=float(np.max(N)),peak_foot_normal_N=float(np.max(fz)),
           floor_mean_slip_mps=float(np.sum(slips)/np.sum(press)),
           ankle_peak_torque_Nm=np.max(abs(tau[:,[4,5,10,11]]),axis=0).tolist(),
           max_joint_speed_rps=float(np.max(abs(v[:,6:35]))),
           palm_q95_N=percentile(N,N,.95),
           sensor_palm_duty=np.mean(hand_support,axis=0).tolist(),
           ball_min_normal_N=float(ball_floor_N.min()),
           ball_max_ground_gap_mm=float(np.max(q[:,38]-cfg.R,initial=0.)*1000),
           ball_time_above_surface_fraction=float(np.mean(q[:,38]>=cfg.R)),
           ball_max_above_surface_s=duration_max(q[:,38]>=cfg.R,dt),
           ball_ground_mean_slip_mps=float(np.dot(ball_floor_slip,ball_floor_N)/norm_floor),
           rolling_integral_x_m=float(cfg.R*np.sum(ball_rate[:,1])*dt),
           depth_by_pair_mm_ball_pad_sole=(np.max(depth,axis=0)*1000).tolist(),
           max_joint_violation_rad=float(max(0.,pos_violation.max())),
           min_joint_limit_margin_rad=float(-pos_violation.max()),
           max_actuator_limit_ratio=float(np.max(np.abs(tau)/limit)),
           max_joint_abs_speeds=np.max(abs(v[:,6:35]),axis=0).tolist(),
           positive_joint_work_J=float(np.maximum(0,power).sum()*dt),
           negative_joint_work_J=float(np.minimum(0,power).sum()*dt),
           delta_ball_potential_J=float(gain),
           final_halfsec_speed_max_mps=float(np.abs(v[-round(.5/dt):,35]).max()),
           step_max_error=np.max(step_err,axis=0).tolist(),
           force_err=float(np.max(abs(force-s['F'][:,2:]))))
    if surface is not None:
        sep=surface.gap(q[:,36:39],cfg.R)
        station=np.array([surface.project(x) for x in q[:,36:39]])
        station_end=surface.project(d.qpos[36:39])
        grade_angle=np.array([surface.angle(x) for x in station])
        arc=station-cfg.R*grade_angle
        center_progress=station_end-cfg.R*surface.angle(station_end)-arc[0]
        base_clearance=[]
        for x in q[:,:3]:
            c,R=surface.frame(surface.project(x))
            base_clearance.append(float(R[:,2]@(x-c)))
        r.update(ball_max_ground_gap_mm=float(np.max(sep,initial=0.)*1000),
                 ball_time_above_surface_fraction=float(np.mean(sep>=0.)),
                 ball_max_above_surface_s=duration_max(sep>=0.,dt),
                 contact_arc_m=float(station_end-station[0]),centerline_arc_m=float(center_progress),
                 ball_height_gain_m=float(gain/(cfg.mass*9.81)),
                 min_pelvis_clearance_m=float(min(base_clearance)),
                 time_to_6m_s=float(np.min(times[arc-arc[0]>=6.],initial=np.inf)),
                 true_grade_start_end_deg=[float(np.rad2deg(a)+cfg.slope) for a in (grade_angle[0],grade_angle[-1])],
                 rolling_integral_center_arc_m=r.pop('rolling_integral_x_m'))
    r={k:(None if isinstance(v,float) and not np.isfinite(v) else v) for k,v in r.items()}
    (OUT/f'{name}_audit.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf8')
    np.savez_compressed(OUT/f'{name}_contact.npz',t=times,pad_N=counts,angle=angle,foot_N=press,
                        foot_slip=slips/np.maximum(1e-8,press),hand_slip=sliding/np.maximum(1e-8,N),tau=tau,
                        site_xyz=xpose,shaft=shaft,cop=cop,spread=spread,torso=torso,wide=wide,
                        ball_slip=ball_floor_slip,ball_rate=ball_rate,depth=depth,ball_floor_N=ball_floor_N)
    print(json.dumps(r,indent=1))
    return r

if __name__=="__main__":
    audit(sys.argv[1] if len(sys.argv)>1 else "d25")
