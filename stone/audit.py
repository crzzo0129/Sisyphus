"""Independent physics-step checks on saved trajectories. No root actuation."""
import sys, argparse, json
from pathlib import Path
import numpy as np
import mujoco as mj

def audit(m, npz, out, deg):
    keys=("qpos","qvel","ctrl")
    Q,V,U=[npz[k] for k in keys]
    assert np.isfinite(Q).all() and np.isfinite(V).all() and np.isfinite(U).all()
    n=len(Q)
    assert m.nu==29 and len(V)==len(U)==n
    dt=m.opt.timestep
    direct=m.actuator_trnid[:,0]
    assert list(m.jnt_qposadr[direct])==list(range(7,36))
    # Every interval is integrated from the *recorded start*. Never inject the next pose into a replay.
    d=mj.MjData(m)
    ball=m.geom('ball' if mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,'ball')>=0 else 'stone').id
    floor=m.geom("floor").id
    labels=[m.geom(i).name for i in range(m.ngeom)]
    bid=m.body('boulder').id
    sides=['left','right']
    wrist=[m.body(s+'_wrist_yaw_link').id for s in sides]
    feet=[m.geom(s+'_foot').id for s in sides]
    torso=m.body("torso_link").id
    mass=m.body_mass[bid]
    act_limits=m.jnt_actfrcrange[direct,1]
    cf=np.empty(6)
    pad_force=np.zeros((n,2,9))
    tilt=np.zeros((n,2))
    fstone=np.zeros((n,3))
    feet_f=np.zeros((n,2))
    foot_slip=np.zeros((n,2))
    inactive=np.zeros((n,3))
    errors=np.zeros((n,2))
    pitch=np.zeros(n)
    sat=np.zeros((n,29))
    pos_work=0.
    max_pen=0.
    unique={}
    for i,(q,v,u) in enumerate(zip(Q,V,U)):
        d.qpos[:]=q
        d.qvel[:]=v
        d.ctrl[:]=u
        d.qacc_warmstart[:]=0.
        mj.mj_step(m,d)
        if i<n-1:
            errors[i,0]=np.max(abs(d.qpos-Q[i+1]))
            errors[i,1]=np.max(abs(d.qvel-V[i+1]))
        world=d.xmat[torso].reshape(3,3)
        pitch[i]=np.rad2deg(np.arctan2(world[0,2],world[2,2]))-deg
        sat[i]=abs(d.qfrc_actuator[6:35])/act_limits
        pos_work+=np.maximum(0,d.qfrc_actuator[6:35]*v[6:35]).sum()*dt
        for j in range(d.ncon):
            c=d.contact[j]
            a,b=int(c.geom1),int(c.geom2)
            mj.mj_contactForce(m,d,j,cf)
            if cf[0]<1e-5: continue
            max_pen=max(max_pen,-float(c.dist))
            if floor in (a,b):
                g=b if a==floor else a
                if g==ball: continue
                if g not in feet:
                    inactive[i,0]+=cf[0]
                else:
                    side=feet.index(g)
                    feet_f[i,side]+=cf[0]
                    body=int(m.geom_bodyid[g])
                    w=d.cvel[body,:3]
                    r=c.pos-d.subtree_com[m.body_rootid[body]]
                    vel=d.cvel[body,3:]+np.cross(w,r)
                    foot_slip[i,side]+=np.linalg.norm(vel[:2])*cf[0]
                continue
            if ball not in (a,b): continue
            other=b if a==ball else a
            name=labels[other]
            f=(1 if b==ball else -1)*(c.frame.reshape(3,3).T@cf[:3])
            fstone[i]+=f
            unique[name]=unique.get(name,0.)+f[0]*dt
            if '_pad_' not in name:
                inactive[i,1]+=cf[0]
                if 'head' in name: inactive[i,2]+=cf[0]
                continue
            side=int(name.startswith('right'))
            pad_force[i,side,int(name[-1])]+=cf[0]
            axis=d.xmat[wrist[side]].reshape(3,3)[:,0]
            cosine=axis@c.frame[:3]*(1 if b==ball else -1)
            tilt[i,side]+=np.rad2deg(np.arccos(np.clip(cosine,-1.,1.)))*cf[0]
    p=pad_force.sum(2)
    loaded=p>15.
    significant=pad_force>=np.maximum(p[:,:,None]*.1,.5)
    stone_s=Q[:,36]-Q[0,36]
    def crossings(meters):
        return float(np.argmax(stone_s>=meters)*dt) if np.any(stone_s>=meters) else None
    def weighted(a,b):
        return float((a*b).sum()/max(b.sum(),1.e-10))
    summary=dict(samples=n,dt=dt,elapsed_s=n*dt,progress_m=stone_s[-1],max_progress_m=max(stone_s),
                s3_time=crossings(3),s6_time=crossings(6),speed_mps=stone_s[-1]/((n-1)*dt),
                max_ball_y_m=max(abs(Q[:,37])),max_robot_y_m=max(abs(Q[:,1])),
                max_rollback_m=max(np.maximum.accumulate(stone_s)-stone_s),
                min_height_m=min(Q[:,2]),mean_torso_deg=pitch.mean(),peak_ground_nonfoot_N=max(inactive[:,0]),
                peak_nonpad_N=max(inactive[:,1]),peak_head_N=max(inactive[:,2]),
                max_step_position_error=errors[:,0].max(),max_step_velocity_error=errors[:,1].max(),
                p99_velocity_error=np.percentile(errors[:,1],99),
                peak_penetration_mm=1000*max_pen,mean_pad_angle_deg=tilt.sum()/max(1.e-10,p.sum()),
                peak_pad_N=p.max(),peak_torque_ratio=sat.max(),joint_positive_work_J=pos_work,
                pct_loaded_hand_samples_3sites=100*np.sum((significant.sum(2)>=3)&loaded)/max(1,loaded.sum()),
                pct_impulse_3sites=100*weighted((significant.sum(2)>=3),p),
                effective_pad_sites=weighted(p**2/np.maximum(1e-9,(pad_force**2).sum(2)),p),
                mean_shear_velocity_mps=foot_slip.sum()/max(1.e-10,feet_f.sum()),
                propulsive_Ns=fstone[:,0].sum()*dt, ball_height_gain_m=stone_s[-1]*np.sin(np.deg2rad(deg)),
                left_pct=100*p[:,0].sum()/max(1.e-10,p.sum()),both_below_10N_pct=100*(p.max(1)<=10).mean(),
                contact_impulses=unique)
    print(json.dumps({k:round(v,6) if isinstance(v,float) else v for k,v in summary.items() if k!='contact_impulses'},indent=2),flush=True)
    out=Path(out)
    out.parent.mkdir(exist_ok=True,parents=True)
    out.with_suffix('.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    np.savez_compressed(out.with_suffix('.npz'),pad=pad_force,feet=feet_f,tilt_sum=tilt,robot_force=fstone,
        foot_slip=foot_slip,rollout_errors=errors,torso=pitch,torque_ratio=sat,excluded=inactive)
    return summary

if __name__=='__main__':
    from gait_seed.scene import Scene,make
    ap=argparse.ArgumentParser()
    ap.add_argument('trajectory')
    ap.add_argument('output')
    ap.add_argument('--slope',type=float,default=12.)
    args=ap.parse_args()
    audit(make(Scene(slope=args.slope)), np.load(args.trajectory), args.output,args.slope)
