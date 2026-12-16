"""Independent acceptance tests on one continuous native simulation.

All forces are read after mj_step. The force impulse fraction in the face of the
palm is a distributional measure, not the actual area of a continuum contact.
"""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
import mujoco as mj
from .reintegrate import from_file

def longest(mask,dt):
    x=np.diff(np.r_[False,mask,False].astype(int))
    return dt*max(np.flatnonzero(x<0)-np.flatnonzero(x>0),default=0)

def qtile(x,m,q):
    active=m>0
    xs,ms=x[active],m[active]
    if len(xs)==0:return None
    ii=np.argsort(xs)
    return float(xs[ii][np.searchsorted(ms[ii].cumsum(),ms.sum()*q)])

def safe(x):return float(x) if np.isfinite(x) else None

def stats(total,pad,xy,slip,aim,dt):
    w=pad/np.maximum(total[:,:,None],1.e-8)
    center=(xy*w[:,:,:,None]).sum(2)
    offsets=xy-center[:,:,None,:]
    cov=np.einsum('...c,...ci,...cj->...ij',w,offsets,offsets)
    sd=np.sqrt(np.maximum(np.linalg.eigvalsh(cov),0))
    multi=(w>=.1).sum(2)>=3
    loose=multi&(sd[:,:,0]>=.006)
    strong=multi&(sd[:,:,0]>=.008)&(sd[:,:,1]>=.010)
    loaded=total>=10
    def imp(mask):return float((total*mask).sum()/max(1.e-8,total.sum()))
    sumN=total.sum(1)
    ratio=total[:,0]/np.maximum(sumN,1.e-6)
    # Require 30ms of uninterrupted dominance on the new side to count a transfer.
    dom=np.where(sumN>15,np.where(ratio>.70,1,np.where(ratio<.30,-1,0)),0)
    nn=max(1,round(.030/dt))
    state=last=k=0
    changes=overlaps=0
    timestamps=[]
    for i,c in enumerate(dom):
        if not c or c!=last:k=0
        k+=1
        if c!=0 and k>=nn:
            if state!=0 and c!=state:
                changes+=1
                timestamps.append(float((i+1-nn)*dt))
                both=loaded[max(0,stamp-nn):i+1].all(1)
                overlaps+=int(np.any(both))
            state=c
            stamp=i
        last=c
    result=dict(palm_impulse_2d_pct=100*imp(strong),impulse_minor6_pct=100*imp(loose),
              impulse_three_pct=100*imp(multi),impulse_single80_pct=100*imp(w.max(2)>.8),
              force_weighted_slide_mps=slip.sum()/max(1.e-8,total.sum()),
              weighted_aim_deg_p50=qtile(aim,total,.5),weighted_aim_deg_p95=qtile(aim,total,.95),
              normal_peak_N=total.max(),normal_pair_peak_N=sumN.max(),single_site_peak_N=pad.max(),
              min_total_load_N=sumN.min(),left_share_pct=100*total[:,0].sum()/max(1.e-8,sumN.sum()),
              both_under10_pct=100*(~loaded.any(1)).mean(),
              both_under10_longest_ms=1.e3*longest(~loaded.any(1),dt),
              both_off_longest_ms=1.e3*longest(sumN<.001,dt),
              handoffs=changes,overlap_transfers=overlaps,
              handoff_interval_med_s=float(np.median(np.diff(timestamps))) if changes>1 else None)
    return result,sd,center,dom

def analyze(name,save=None):
    m,a,scene=from_file(name)
    d=mj.MjData(m)
    q,v,u=a['qpos'],a['qvel'],a['ctrl']
    d.qpos[:]=q[0]; d.qvel[:]=v[0]
    dt=m.opt.timestep
    assert m.nu==29 and np.array_equal(m.actuator_trnid[:,0],np.arange(1,30))
    assert m.neq==0 and not np.any(m.body_mocapid>=0)
    assert not np.any(d.qfrc_applied) and not np.any(d.xfrc_applied)
    ball=m.geom('stone' if 'hand_mu' in scene else 'ball').id
    floors={j for j in range(m.ngeom) if m.geom(j).name=='floor' or m.geom(j).name.startswith('grade_')}
    grade=(json.loads(str(a['meta'])) if 'meta' in a else
           json.loads(Path(name).with_suffix('.json').read_text(encoding='utf8'))).get('grade')
    visited={'foot':set(),'ball':set()}
    ground_count=0
    axis_min=1.
    if grade:
        from .hill import profile_for
        surface=profile_for(grade)
        stations=np.array([surface.project(p0) for p0 in q[:,36:39]])
        angles=np.array([surface.angle(s) for s in stations])
        tangents=np.stack([np.cos(angles),np.zeros(len(q)),np.sin(angles)],axis=-1)
    torso=m.body('torso_link').id
    feet=[m.geom(s+'_foot').id for s in ('left','right')]
    wrists=[m.body(s+'_wrist_yaw_link').id for s in ('left','right')]
    names=[m.geom(j).name for j in range(m.ngeom)]
    n=len(q)
    err=np.zeros((n,2))
    brace=np.zeros(n)
    zone=np.full((n,3),np.nan)
    palm_r=np.empty((n,2,3))
    base_xyz=np.empty((n,2,3))
    F=np.zeros((n,2,9));xy=np.zeros((n,2,9,2))
    slips=np.zeros((n,2));tilt=np.zeros((n,2))
    ground=np.zeros((n,2))
    shear=np.zeros_like(ground)
    ballz=np.zeros(n);roll=np.zeros(n)
    torque=np.zeros((n,29))
    normal_x=np.zeros(n);rot=np.zeros(n)
    depth=defaultdict(float);other=defaultdict(float);otherpeak=defaultdict(float)
    peak_self=0.
    axis_angle=np.zeros((n,2))
    cf=np.empty(6);jac=np.empty((3,m.nv))
    def vel(g,cp):
        mj.mj_jac(m,d,jac,None,cp,m.geom_bodyid[g])
        return jac@v[i]
    for i in range(n):
        err[i,0]=np.max(np.abs(q[i]-d.qpos))
        err[i,1]=np.max(np.abs(v[i]-d.qvel))
        d.ctrl[:]=u[i]
        mj.mj_step(m,d)
        torque[i]=d.qfrc_actuator[6:35]
        T=d.xmat[torso].reshape(3,3)
        rot[i]=np.degrees(np.arctan2(T[0,2],T[2,2]))-scene['slope']
        for s,body in enumerate(wrists):
            A=d.xmat[body].reshape(3,3)[:,0]
            direction=q[i,36:39]-d.xpos[body]-.105*A
            palm_r[i,s]=d.xmat[body].reshape(3,3).T@(q[i,36:39]-d.xpos[body])
            base_xyz[i,s]=direction
            axis_angle[i,s]=np.degrees(np.arccos(np.clip((direction@A)/np.linalg.norm(direction),-1.,1.)))
        for j,c in enumerate(d.contact):
            g1,g2=c.geom
            mj.mj_contactForce(m,d,j,cf)
            if cf[0]<1.e-6:continue
            if g1 in floors or g2 in floors:
                floor=g1 if g1 in floors else g2
                g=g1 if g2==floor else g2
                ground_count+=1
                C=c.frame.reshape(3,3)
                if grade and grade.get('kind')=='arc_crest':
                    if m.geom_type[floor]==mj.mjtGeom.mjGEOM_MESH:
                        from .crest_scene import hull_normal
                        assert surface.g.top=='circlemesh'
                        normal=hull_normal(surface,c.pos)
                    elif m.geom_type[floor]==mj.mjtGeom.mjGEOM_CYLINDER:
                        radial=c.pos-d.geom_xpos[floor]
                        radial[1]=0.
                        normal=radial/np.linalg.norm(radial)
                    else:normal=d.geom_xmat[floor].reshape(3,3)[:,2]
                    axis_min=min(axis_min,(1. if g1==floor else -1.)*(C[0]@normal))
                else:
                    axis_min=min(axis_min,abs(C[0]@d.geom_xmat[floor].reshape(3,3)[:,2]))
                if g==ball:
                    key='ball_ground'
                    ballz[i]+=cf[0]
                    roll[i]+=cf[0]*np.linalg.norm(C[1:]@vel(g,c.pos))
                    visited['ball'].add(int(floor))
                elif g in feet:
                    key='foot'
                    s=feet.index(g)
                    ground[i,s]+=cf[0]
                    shear[i,s]+=cf[0]*np.linalg.norm(C[1:]@vel(g,c.pos))
                    visited['foot'].add(int(floor))
                else:
                    key='floor_'+names[g]
                    other[key]+=dt*cf[0];otherpeak[key]=max(otherpeak[key],float(cf[0]))
            elif ball in (g1,g2):
                g=g1 if g2==ball else g2
                B=c.frame.reshape(3,3)
                ff=(1 if g2==ball else -1)*(B.T@cf[:3])
                normal_x[i]+=(ff@tangents[i] if grade else ff[0])
                if '_pad_' in names[g]:
                    key='pad'
                    s=int(names[g].startswith('right'))
                    k=int(names[g].rsplit('_',1)[-1])
                    F[i,s,k]+=cf[0]
                    wrist=wrists[s]
                    xy[i,s,k]=(d.xmat[wrist].reshape(3,3).T@(c.pos-d.xpos[wrist]))[1:3]
                    dv=B@(vel(g,c.pos)-vel(ball,c.pos))
                    slips[i,s]+=cf[0]*np.linalg.norm(dv[1:])
                else:
                    if names[g] in ('chest_pad','shell_torso_link','shell_logo_link','guard_chest','guard_sternum','guard_torso'):
                        r=T.T@(c.pos-d.xpos[torso])
                        zone[i]=r if brace[i]==0 else (zone[i]*brace[i]+r*cf[0])/(brace[i]+cf[0])
                        brace[i]+=cf[0]
                    key='ball_'+names[g]
                    other[key]+=dt*cf[0];otherpeak[key]=max(otherpeak[key],float(cf[0]))
            else:
                key='self_'+names[g1]+'_'+names[g2]
                peak_self=max(peak_self,float(cf[0]))
            depth[key]=max(depth[key],float(-c.dist*1000.))
    gaps=np.full((n,2),np.inf)
    for j,name0 in enumerate(names):
        if '_pad_' not in name0:continue
        side=int(name0.startswith('right'))
        if m.geom_bodyid[j]!=wrists[side]:continue
        R=np.empty(9)
        mj.mju_quat2Mat(R,m.geom_quat[j])
        dist=(palm_r[:,side]-m.geom_pos[j])@R.reshape(3,3)
        if m.geom_type[j]==mj.mjtGeom.mjGEOM_BOX:
            boxdis=np.maximum(np.abs(dist)-m.geom_size[j],0.)
            gap=np.linalg.norm(boxdis,axis=1)
        elif m.geom_type[j]==mj.mjtGeom.mjGEOM_SPHERE:
            gap=np.linalg.norm(dist,axis=1)-m.geom_size[j,0]
        else:continue
        gaps[:,side]=np.minimum(gaps[:,side],gap-m.geom_size[ball,0])
    total=F.sum(2)
    pressure,sd,cop,dom=stats(total,F,xy,slips,axis_angle,dt)
    x=np.r_[q[:,36],d.qpos[36]]-q[0,36]
    lim=m.jnt_actfrcrange[1:30,1]
    rat=np.abs(torque)/lim
    margin=np.minimum(q[:,7:36]-m.jnt_range[1:30,0],m.jnt_range[1:30,1]-q[:,7:36])
    angle=np.radians(scene['slope'])
    lift=x[-1]*np.sin(angle)+(d.qpos[38]-q[0,38])*np.cos(angle)
    topo={}
    if grade:
        radius=scene.get('radius',scene.get('R',.72))
        s1=surface.project(d.qpos[36:39])
        xr=np.r_[stations-radius*angles,s1-radius*surface.angle(s1)]
        x=xr-xr[0]
        topo=dict(grade=grade,terrain_quality=surface.quality(),final_deg=float(scene['slope']+np.degrees(surface.angle(s1))),
                  surfaces=len(floors),visited={k:len(v0) for k,v0 in visited.items()})
    work=torque*v[:,6:35]*dt
    d0=float(np.absolute(v[0]).max())
    out=dict(n=n,dt=dt,duration_s=n*dt,mass=scene['mass'],slope=scene['slope'],
       starts_at_rest=bool(d0<1.e-6),peak_initial_speed=d0,max_replay_error=err.max(0).tolist(),
       distance_m=x[-1],lateral_peak_m=np.abs(q[:,37]).max(),
       rollback_max_mm=1000*(np.maximum.accumulate(x)-x).max(),height_gain_m=lift,
       min_ground_alignment=axis_min,ground_contacts=int(ground_count),**topo,
       advance_speed_mps=x[-1]/(n*dt),world_lean_deg_p5_med_p95=np.percentile(rot,[5,50,95]).tolist(),
       external_impulse_others_Ns=dict(other),peak_others_N=dict(otherpeak),peak_self_N=peak_self,
       min_sole_pair_N=ground.sum(1).min(),min_ball_N=ballz.min(),ball_air_pct=100*(ballz<1.e-4).mean(),
       max_air_ms=longest(ballz<1.e-4,dt)*1000,mean_sole_slide_mps=shear.sum()/max(1.,ground.sum()),
       sole_air_pct=100*(ground.sum(1)<1.).mean(),max_sole_air_ms=1000*longest(ground.sum(1)<1.,dt),
       ball_slide_mps=roll.sum()/max(1.,ballz.sum()),mean_uphill_N=normal_x.mean(),max_depth_mm=dict(depth),
       peak_actuator_ratio=rat.max(),saturation_any_pct=100*(rat>=.9999).any(1).mean(),
       peak_wrist_Nm=abs(torque[:,[19,20,21,26,27,28]]).max(),minimum_joint_margin_rad=margin.min(),
       peak_wrist_pitch_yaw_Nm=abs(torque[:,[20,21,27,28]]).max(),
       peak_joint_speed=float(abs(v[:,6:35]).max()),joint_positive_J=np.maximum(work,0).sum(),**pressure)
    if np.isfinite(gaps).all():
        clear=(gaps>.005)&(total[:,::-1]>10.)
        rises=np.diff(np.vstack([np.zeros(2,dtype=int),clear.astype(int),np.zeros(2,dtype=int)]),axis=0)
        releases=[]
        for side in range(2):
            runs=(np.flatnonzero(rises[:,side]==-1)-np.flatnonzero(rises[:,side]==1))*dt
            releases.append(int((runs>=.040).sum()))
        out.update(releases_5mm_40ms=releases,clearance_p95_mm=(1000.*np.percentile(gaps,95,axis=0)).tolist(),
                   single_clear_and_other_loaded_pct=100.*clear.any(axis=1).mean())
    if np.any(brace):
        mask=brace>1.
        out.update(brace_share_pct=100.*brace.sum()/(brace.sum()+total.sum()),
                   brace_mean_N=brace.mean(),brace_peak_N=brace.max(),brace_min_N=brace.min(),
                   brace_gap_ms=longest(brace<1.,dt)*1e3,
                   brace_height_mm_p0_p50_p100=np.percentile(zone[mask,2]*1000,[0,50,100]).tolist() if mask.any() else [],
                   combined_min_N=(brace+total.sum(1)).min(),
                   combined_under10_longest_ms=longest(brace+total.sum(1)<10.,dt)*1e3)
    for x0 in (3,6,10):
        out[f't{x0}m_s']=dt*np.argmax(x>=x0) if x.max()>=x0 else None
    if save:
        Path(str(save)+'.json').write_text(json.dumps(out,indent=2))
        np.savez_compressed(str(save)+'.npz',pad=F,sole=ground,load=normal_x,ball_N=ballz,torso=rot,torque=torque,
                            minor_major=sd,cop=cop,dom=dom,slide_sum=slips,pressure_xy=xy,sole_slide=shear,progress=x[:-1],brace=brace,brace_local=zone,clearance=gaps,ball_to_pad=base_xyz)
    print(json.dumps({k:v for k,v in out.items() if k in ('distance_m','slope','mass','world_lean_deg_p5_med_p95','lateral_peak_m',
         'palm_impulse_2d_pct','mean_sole_slide_mps','max_depth_mm','max_replay_error','force_weighted_slide_mps',
         'minimum_joint_margin_rad','normal_peak_N','handoffs','overlap_transfers','both_under10_longest_ms')}),flush=True)
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('files',nargs='+')
    ap.add_argument('--out',default='results/checks')
    a=ap.parse_args()
    for fn in a.files:
        root=Path(a.out)
        root.mkdir(exist_ok=True,parents=True)
        analyze(fn,root/Path(fn).stem)
