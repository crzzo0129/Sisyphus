"""Audit ball work, loaded handovers, support geometry and release at 500 Hz.

Native MuJoCo only. Reintegrate q and v exactly once using saved actuator
targets, never resetting the simulation between the first and last samples.
"""
from pathlib import Path
import hashlib,json,argparse,math
import mujoco as mj
import numpy as np
from .hill import profile_for
from .reintegrate import from_file
from .push_metrics import release_stats

def replay(path):
    m,a,scene=from_file(path)
    meta=json.loads(str(a['meta']))
    assert scene['course']['kind']=='arc_crest' and not scene['course'].get('warp_training')
    assert m.nu==29 and (m.nq,m.nv)==(43,41) and not m.neq and not any(m.body_mocapid>=0)
    assert not np.any(m.opt.gravity[1])
    assert np.array_equal(m.actuator_trnid[:,0],np.arange(1,30))
    s=profile_for(scene['course'])
    up=-m.opt.gravity/9.81
    assert abs(s.tangent@up)<1.e-9
    q=np.vstack((a['qpos'],a['qpos_final']))
    v=np.vstack((a['qvel'],a['qvel_final']))
    ctrl=a['ctrl']
    n=len(ctrl)
    dt=float(m.opt.timestep)
    assert n+1==len(v)==len(q) and dt==.002
    assert n%10==0 and np.array_equal(ctrl,np.repeat(ctrl[::10],10,axis=0))
    x=path.parent/'checks'/path.name
    data=np.load(x)
    check=json.loads(x.with_suffix('.json').read_text())
    assert max(check['max_replay_error'])<1e-7 and check['n']==n
    stone=m.geom('stone').id
    bid=m.geom_bodyid[stone]
    mass=m.body_mass[bid]
    inertia=m.body_inertia[bid]
    radius=scene['radius']
    np.testing.assert_allclose(inertia,mass*scene['kappa']*radius**2)
    np.testing.assert_allclose(m.body_ipos[bid],0.)
    assert m.jnt_dofadr[m.joint('boulder_free').id]==35
    feet=[m.geom(side+'_foot').id for side in ('left','right')]
    pads={m.geom(f'{side}_pad_{k}').id:(j,k) for j,side in enumerate(('left','right')) for k in range(9)}
    surfaces={m.geom('floor' if i==0 else f'grade_{i:03d}').id:i for i in range(len(scene['course']['shapes']))}
    # The convex test uses one shape for three physical regions. Preserve
    # separate impulse and coverage tests for the crown and plateau.
    hull=s.g.top=='circlemesh'
    count=len(surfaces)+2*int(hull)
    low=math.radians(-s.g.initial_deg)
    high=math.radians(s.g.high_deg-s.g.initial_deg)
    expected={}
    for g,i in surfaces.items():
        rot=np.empty(9)
        mj.mju_quat2Mat(rot,m.geom_quat[g])
        if hull and i==count-3:
            assert m.geom_type[g]==mj.mjtGeom.mjGEOM_MESH
        elif i==count-2:
            assert m.geom_type[g]==mj.mjtGeom.mjGEOM_CYLINDER
            np.testing.assert_allclose(m.geom_pos[g],s.center,atol=1e-8)
        else:
            assert m.geom_type[g]==mj.mjtGeom.mjGEOM_BOX
            expected[g]=rot.reshape(3,3)[:,2].copy()
    d=mj.MjData(m)
    d.qpos[:]=q[0]
    d.qvel[:]=v[0]
    cf=np.empty(6)
    z=np.zeros(m.nv)
    err=np.zeros((n,2))
    forces=np.zeros((n,2,9))
    with_vest=bool(scene.get('vest'))
    relay=False
    if with_vest:
        from .motion import read
        task=meta['task']
        selected=task['alternate'] if task.get('branch',0) else task['motion']
        relay=bool(np.max(np.asarray(read(selected)['loads'])[:,2])>10.)
    chest=m.geom('chest_pad').id if with_vest else -1
    chest_N=np.zeros(n)
    wrench=np.zeros((n,5,6))
    grf=np.zeros((n,3))
    rear=np.zeros((n,2))
    contact=np.zeros((count,3))
    errors=np.zeros((n,3))
    bad=np.zeros(n)
    residual=np.zeros(n)
    correction=np.zeros((n,29))
    tau=data['torque']
    for i in range(n):
        assert not np.any(d.qfrc_applied) and not np.any(d.xfrc_applied)
        d.ctrl[:]=ctrl[i]
        mj.mj_step(m,d)
        err[i,0]=np.max(abs(d.qpos-q[i+1]))
        err[i,1]=np.max(abs(d.qvel-v[i+1]))
        correction[i]=tau[i]-d.qfrc_actuator[6:35]
        # mj_step retains the pre-integration geom transforms, constraints
        # and contact wrenches, even though qpos and qvel have advanced.
        for j,foot in enumerate(feet):
            u=s.tangent@d.geom_xmat[foot].reshape(3,3)
            rear[i,j]=(d.geom_xpos[foot]-s.last)@s.tangent-abs(u)@m.geom_size[foot]
        for k,c in enumerate(d.contact):
            if c.efc_address<0:continue
            mj.mj_contactForce(m,d,k,cf)
            if cf[0]<=0.:continue
            left,right=c.geom
            frame=c.frame.reshape(3,3)
            if stone in (left,right):
                sign=-1. if left==stone else 1.
                other=left if right==stone else right
                if other in pads:
                    j,h=pads[other]
                    forces[i,j,h]+=cf[0]
                elif other==chest:
                    j=4
                    chest_N[i]+=cf[0]
                else:j=2 if other in surfaces else 3
                z.fill(0.)
                mj.mj_applyFT(m,d,sign*cf[:3]@frame,sign*cf[3:]@frame,c.pos,bid,z)
                wrench[i,j]+=z[35:]
            if left in surfaces or right in surfaces:
                g,other=(left,right) if left in surfaces else (right,left)
                actual=frame[0] if g==left else -frame[0]
                if other==stone:j=2
                elif other in feet:j=feet.index(other)
                else:bad[i]+=cf[0];continue
                region=surfaces[g]
                if hull and region==count-3:
                    dx,_,dz=c.pos-s.center
                    beta=math.atan2(-dx,dz)
                    region=count-1 if beta<low else count-3 if beta>high else count-2
                    beta=max(low,min(high,beta))
                    normal=np.array([-math.sin(beta),0.,math.cos(beta)])
                elif region==count-2:
                    local=c.pos-s.center
                    local[1]=0.
                    normal=local/np.linalg.norm(local)
                else:normal=expected[g]
                delta=math.degrees(math.acos(min(1.,max(-1.,actual@normal))))
                errors[i,j]=max(errors[i,j],delta)
                grf[i,j]+=cf[0]
                contact[region,j]+=cf[0]*dt
            elif not ((left==stone and (right in pads or right==chest)) or (right==stone and (left in pads or left==chest))):
                bad[i]+=cf[0]
        residual[i]=np.max(abs(wrench[i].sum(0)-d.qfrc_constraint[35:]))
    print('Replay',n,'max error',err.max(),'force residual',residual.max(),flush=True)
    np.testing.assert_allclose(correction,0.,rtol=0.,atol=1.e-7)
    np.testing.assert_allclose(forces,data['pad'],rtol=1.e-6,atol=1.e-7)
    np.testing.assert_allclose(grf[:,:2],data['sole'],rtol=1.e-6,atol=1.e-7)
    work=dt*np.einsum('nbi,ni->b',wrench,.5*(v[:-1,35:]+v[1:,35:]))
    U=-mass*m.opt.gravity@(q[-1,36:39]-q[0,36:39])
    def ke(speed):return .5*(mass*np.sum(speed[35:38]**2)+np.dot(inertia,speed[38:]**2))
    kinetic=ke(v[-1])-ke(v[0])
    bias=-.5*dt*mass*m.opt.gravity@(v[-1,35:38]-v[0,35:38])
    mismatch=U+kinetic-work.sum()-bias
    station=np.array([s.project(z) for z in q[:,36:39]])
    angle=np.array([s.angle(z) for z in station])
    grade=s.g.initial_deg+np.degrees(angle)
    arc=station-radius*angle
    loaded=grade[:-1]>=5.
    tail=slice(-500,None)
    straight=(grade[:-1]>=s.g.high_deg-.01)&(station[:-1]<s.begin-.2)
    separation=s.gap(q[:,36:39],radius)
    hand=forces.sum(2)
    lean=data['torso']
    if with_vest:np.testing.assert_allclose(chest_N,data['brace'],rtol=1.e-6,atol=1.e-7)
    total=hand.sum(1)+chest_N
    load=total if relay else hand.max(1)
    end=int(np.flatnonzero(total>1.)[-1])+1
    hits=np.flatnonzero(chest_N>10.)
    phase=slice(hits[0],1+hits[-1]) if len(hits) else slice(0,0)
    share_chest=chest_N[phase].sum()/max(1.,total[phase].sum())
    chest_ok=(len(hits)*dt>=4. and share_chest>=.5 and
              np.max(hand[:hits[0]],initial=0.)>=30. and
              np.max(hand[hits[-1]+1:],initial=0.)>=30.) if relay else chest_N.max()<2.
    top_m=(q[:,36:39]-s.last)@s.tangent
    first_foot=int(np.flatnonzero(rear.min(1)>0.)[0])
    first_ball=int(np.flatnonzero(top_m>=0.)[0])
    peak_tau=abs(tau)/m.jnt_actfrcrange[1:30,1]
    joint_gap=np.minimum(q[:,7:36]-m.jnt_range[1:30,0],m.jnt_range[1:30,1]-q[:,7:36])
    vmax=lambda sl:float(np.max(np.linalg.norm(v[-501:,sl],axis=1)))
    ball=vmax(slice(35,38))
    body=vmax(slice(0,3))
    spin=vmax(slice(38,41))
    rr=np.max(np.maximum.accumulate(arc)-arc)
    drift=abs(q[:,37]).max()
    share=forces/np.maximum(hand[:,:,None],1e-9)
    std=data['minor_major']
    loose=((share>=.1).sum(2)>=3)&(std[:,:,0]>=.006)
    broad=loose&(std[:,:,0]>=.008)&(std[:,:,1]>=.010)
    def portion(mask):return (mask[loaded]*hand[loaded]).sum()/hand[loaded].sum()
    window=hand[loaded]
    side=window[:,0]/window.sum(1).clip(1e-6)
    dominant=np.where(window.sum(1)>=15.,np.where(side>.70,1,np.where(side<.30,-1,0)),0)
    last=block=previous=0
    dates=[]
    for i,sign in enumerate(dominant):
        if not sign or sign!=previous:block=0
        block+=1
        if sign and block>=round(.03/dt):
            if last and sign!=last:
                span=window[stamp:i+1]
                dates.append((float((i+1-round(.03/dt))*dt),float((span.min(1)>=10.).sum()*dt)))
            last=sign
            stamp=i
        previous=sign
    checks=dict(no_external=True,initial_rest=abs(v[0]).max()<1.e-8,
                replay=err.max()<1.e-7 and meta['rollout']['horizon'],
                whole_deck=top_m[-1]>.72 and rear[tail].min()>.10 and grade.max()>=s.g.high_deg-.01,
                visited=np.all(contact[-2:]>1.),correct_normals=errors.max()<2.,
                continuous_foot=grf[:,:2].sum(1).min()>10. and grf[tail,:2].min()>20.,
                sphere_loaded=grf[:,2].min()>10. and separation.max()<1.e-6,
                pushing=load[loaded].min()>=10.,released=total[tail].max()<1.,chest_task=chest_ok,
                intended_only=bad.max()<1.e-5,no_saturation=peak_tau.max()<.9999,
                range=joint_gap.min()>0. and q[:,[10,16]].min()>.15,
                stay_on_course=rr<.02 and drift<.10,stance=body<.005 and ball<.005 and spin<.015,
                work=abs(mismatch)<1e-5 and residual.max()<1.e-6 and abs(work[3])<1e-8)
    result=dict(frames=n,dt=dt,control_hz=50,duration_s=n*dt,model=meta['task']['motion'],
        control_reserve=meta['task'].get('reserve',0.),qhash=hashlib.sha256(q[:-1].tobytes()).hexdigest(),
        replay_peak=err.max(0).tolist(),deck_crossing_s=dt*first_ball,foot_crossing_s=dt*first_foot,
        max_rollback_m=rr,max_drift_m=drift,center_path_m=arc[-1]-arc[0],rise_m=U/(mass*9.81),
        first_unloaded_s=end*dt,coast_m=top_m[-1]-top_m[end],end_m=top_m[-1],end_rear=rear[tail].min(),
        ball_mps=ball,pelvis_mps=body,spin_rad_s=spin,feet_min_N=grf[:,:2].sum(1).min(),
        stone_min_N=grf[:,2].min(),unexpected_peak_N=bad.max(),normal_error_deg=errors.max(0).tolist(),
        impulse_Ns=contact.tolist(),constraint_error=residual.max(),work_L_R_floor_other_J=work[:4].tolist(),
        work_chest_J=work[4],chest_s=dt*len(hits),chest_share=share_chest,chest_peak_N=chest_N.max(),
        sole_peak_N=grf[:,:2].sum(1).max(),
        gravity_J=U,kinetic_J=kinetic,gravity_integration_bias_J=bias,energy_error_J=mismatch,
        lean_upper_deg=np.median(lean[straight]),lean_end_deg=np.median(lean[tail]),handoffs=len(dates),
        with_overlap=sum(d>0 for _,d in dates),overlap_ms=1000.*np.median([d for _,d in dates]),
        grip_min_N=load[loaded].min(),broad_6mm=portion(loose),broad_8_10mm=portion(broad),
        peak_effort=peak_tau.max(),sat_ms=1.e3*dt*(peak_tau.max(1)>=.9999).sum(),
        min_angle_rad=joint_gap.min(),min_knee_rad=q[:,[10,16]].min(),
        checks={k:bool(v) for k,v in checks.items()},passed=bool(all(checks.values())))
    extras={'pushing','chest_task','no_saturation'}
    result['delivery']=bool(all(v for k,v in checks.items() if k not in extras))
    result['delivery_with_margin']=bool(result['delivery'] and checks['no_saturation'])
    result['contact_diagnostics']=release_stats(total,loaded,arc,dt)
    path.with_suffix('.audit.json').write_text(json.dumps(result,indent=2)+'\n')
    np.savez_compressed(path.with_suffix('.audit.npz'),station=station,grade=grade,arc=arc,
                        rear=rear,wrench=wrench,chest_N=chest_N,transfer=np.array(dates),contact_error=errors)
    print('Check',result['passed'],[k for k,v in checks.items() if not v])
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('paths',nargs='+',type=Path)
    for path in p.parse_args().paths:replay(path)
