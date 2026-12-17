"""Native screening for policies that turn under load.

Episodes start at rest unless --phase is explicitly supplied as a tracking
diagnostic. Partial episodes cannot pass the whole-motion test. The original
hulls, 55 Newton iterations, 2 ms timestep and joint limits are retained.
"""
from pathlib import Path
from dataclasses import replace,asdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import argparse,csv,json,hashlib
import numpy as np
import torch
import mujoco as mj
from .screen import Recording,actor_for
from .model import Scene,build
from .task import Task,make_task

def yaw(m,pose):
    d=mj.MjData(m)
    d.qpos[:]=pose
    mj.mj_kinematics(m,d)
    result=[]
    for side in ('left','right'):
        b=int(m.geom(side+'_foot').bodyid[0])
        x=d.xmat[b].reshape(3,3)[:,0]
        result.append(np.rad2deg(np.arctan2(x[1],x[0]))%360.)
    return np.array(result)

def save(path,scene,task,m,q,v,control):
    # Independent replay from the recorded first pose on the unrenamed plant.
    from brace.pivot.scene import Task as Case,make_turn
    if scene.rolling!=.015:raise ValueError('The standard verifier is calibrated for 15 mm')
    from .pivot import task_for,floor_parameters
    case=task_for(scene,Case)
    model,d,_=make_turn(case,True)
    floor_parameters(model,scene,'ball')
    np.testing.assert_array_equal(m.pair_solref,model.pair_solref)
    np.testing.assert_array_equal(m.pair_solimp,model.pair_solimp)
    n=len(q)-1
    assert n==len(control) and not model.neq and not any(model.body_mocapid>=0)
    d.qpos[:]=q[0]
    d.qvel[:]=v[0]
    pressure=np.zeros((n,model.ngeom))
    ids=[model.geom(s+'_foot').id for s in ('left','right')]
    floor=model.geom('floor').id
    ball=model.geom('ball').id
    sole=np.empty((n,2,3))
    foot=np.zeros((n,2,6))
    fr=np.empty((n,2,3,3))
    tau=np.empty((n,29))
    cf=np.zeros(6)
    maxerr=np.zeros(2)
    ground=np.zeros(n)
    for i,u in enumerate(control):
        d.ctrl[:]=u
        mj.mj_step(model,d)
        maxerr=np.maximum(maxerr,[abs(q[i+1]-d.qpos).max(),abs(v[i+1]-d.qvel).max()])
        tau[i]=d.qfrc_actuator[6:35]
        fr[i]=d.geom_xmat[ids].reshape(2,3,3)
        sole[i]=d.geom_xpos[ids]-model.geom_size[ids,2,None]*fr[i,:,:,2]
        for k,c in enumerate(d.contact):
            a,b=c.geom
            if c.efc_address<0:continue
            mj.mj_contactForce(model,d,k,cf)
            if ball in (a,b) and floor in (a,b):ground[i]+=cf[0]
            if ball in (a,b) and floor not in (a,b):
                pressure[i,b if a==ball else a]+=cf[0]
            if floor in (a,b) and (a in ids or b in ids):
                idx=ids.index(b if a==floor else a)
                C=c.frame.reshape(3,3)
                val=cf.reshape(2,3)@C*(1. if a==floor else -1.)
                foot[i,idx,:3]+=val[0]
                foot[i,idx,3:]+=val[1]+np.cross(c.pos-sole[i,idx],val[0])
    assert maxerr.max()<1.e-8,maxerr
    print('independent replay',maxerr)
    path.parent.mkdir(parents=True,exist_ok=True)
    names=[model.geom(i).name for i in range(model.ngeom)]
    np.savez_compressed(path,qpos=q,qvel=v,ctrl=control,t=np.arange(n+1)*scene.dt,tau=tau,
        pressure=pressure,names=names,foot=foot,fr=fr,sole=sole,task=json.dumps(asdict(case)),
        scene=json.dumps(asdict(scene)),ball_ground=ground,
        actor=json.dumps(asdict(task)),source='residual policy')

@torch.inference_mode()
def run(item,outfile=None,inspector=None):
    name,slope,mass,dy,reserve,phase,off,*tau=item
    record,net=actor_for(name)
    cfg=Task(**record['task'])
    sc=Scene(**record['scene'])
    assert cfg.mode=='transfer' and sc.pivot
    cfg.start_phase=phase
    if reserve is not None:cfg.reserve=reserve
    scene=replace(sc,mass=mass,slope=slope)
    if tau and tau[0] is not None:scene=replace(scene,pivot={**scene.pivot,'ball_tau':tau[0]})
    m=build(scene)
    env=Recording(m,scene.dt,cfg.horizon)
    if inspector is not None:env.gauge=inspector(m,env.dec)
    p=make_task(env,sc,cfg)
    p.reset_all(True,dy*.001)
    k0=int(p.phase.item())
    assert p.frames==cfg.horizon
    ctrl=[]
    for k in range(k0,cfg.horizon):
        raw=net(p.observe()) if not off else torch.zeros_like(p.prev)
        _,done,end,_=p.step(raw,reset=False)
        if outfile is not None:ctrl.append(env.d.ctrl.copy())
        if done.item():break
    finished=bool(end.item() and k+1==cfg.horizon)
    q,v,f,tau=env.finish()
    dt=sc.dt
    n=len(f)
    palm=f[:,:18].reshape(n,2,9).sum(2)
    channels=np.column_stack((palm,f[:,19],f[:,20],f[:,18]))
    all_load=channels.sum(1)
    floors=f[:,22:24].sum(1)
    seconds=channels>5.
    spans=seconds.sum(0)*dt
    overlaps=[dt*np.sum(seconds[:,i]&seconds[:,j]) for i,j in ((0,1),(0,2),(2,3),(3,4))]
    mid=np.array([(np.flatnonzero(x).mean() if x.any() else -1.)*dt for x in seconds.T])
    ratio=abs(tau)/m.jnt_actfrcrange[1:30,1]
    saturated=dt*np.sum(ratio.max(1)>.9999)
    range_gap=np.minimum(q[:,7:36]-m.jnt_range[1:30,0],m.jnt_range[1:30,1]-q[:,7:36]).min()
    other=np.sum(f[:,[21,28,29,30]],1)
    x=q[:,36]
    y=q[:,37]
    roll=np.max(np.maximum.accumulate(x)-x)
    target=p.refq[k0:k+1].cpu().numpy()
    real=q[:-1:10]
    angle=yaw(m,q[-1])
    spin=np.max(abs(angle-180.))
    late=max(0,n-250)
    tail=np.linalg.norm(v[late:,35:38],axis=1).max()
    rest=np.linalg.norm(v[late:,:3],axis=1).max()
    ts=dt*np.arange(n)
    early=x[:min(n,round(5.28/dt)+1)]
    sequence=bool(np.all(np.diff(mid[[0,2,3,4]])>0.) and spans.min()>.1 and min(overlaps)>.01)
    reaches=bool(k0==0 and finished and x[-1]-x[0]>2.9 and spin<12. and tail<.02 and rest<.04)
    supported=bool(floors.min()>10. and all_load.min()>10. and f[:,27].min()>10. and other.max()<1.e-5)
    bounded=bool(roll<.06 and np.max(abs(y))<.10 and range_gap>0.)
    ok=bool(reaches and sequence and supported and bounded)
    if outfile is not None:
        assert k0==0
        save(outfile,scene,cfg,m,q,v,np.array(ctrl).repeat(10,axis=0))
    result=dict(checkpoint=Path(name).stem,motion=cfg.motion,slope=slope,mass=mass,dy_mm=dy,reserve=cfg.reserve,
        phase=k0,off=off,episode_s=n*dt,at_s=(k+1)*.02,horizon=finished,progress_m=x[-1]-x[0],
        entry_m=early[-1]-early[0],peak_entry_m=early.max()-early[0],rollback_m=roll,drift_m=max(abs(y)),
        target_error_m=np.linalg.norm(target[:,36:39]-real[:,36:39],axis=1).max(),
        joint_gap=range_gap,tau_peak=ratio.max(),sat_ms=1000.*saturated,ball_speed=tail,root_speed=rest,
        left_deg=angle[0],right_deg=angle[1],palm_left_s=spans[0],palm_right_s=spans[1],chest_s=spans[2],
        shoulder_s=spans[3],back_s=spans[4],min_overlap_s=min(overlaps),sole_min=floors.min(),sole_max=floors.max(),
        floor_imp=scene.pivot.get('ball_impedance',[.94,.99,.0007]),floor_tau=scene.pivot.get('ball_tau',.006),floor_ball_gap_um=(q[:,38].max()-.72)*1.e6,
        floor_under10_ms=dt*1000*np.sum(f[:,27]<10.),floor_ball_min=f[:,27].min(),other=other.max(),support_min=all_load.min(),support_max=all_load.max(),
        under10_ms=dt*1000*np.sum(all_load<10.),sequence=sequence,reaches=reaches,supported=supported,bounded=bounded,
        passed=ok,clean=bool(ok and not saturated),sha256=hashlib.sha256(q.tobytes()).hexdigest())

    if inspector is not None:result.update(env.gauge.report(result,q,v,f))
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('models',nargs='+')
    p.add_argument('--slope',type=float,nargs='+',default=[12.])
    p.add_argument('--mass',type=float,nargs='+',default=[30.])
    p.add_argument('--dy',type=float,nargs='+',default=[0.])
    p.add_argument('--reserve',type=float,nargs='+',default=[None])
    p.add_argument('--phase',type=float,nargs='+',default=[0.])
    p.add_argument('--floor-tau',type=float,nargs='+',default=[None])
    p.add_argument('--off',action='store_true')
    p.add_argument('--save',action='store_true')
    p.add_argument('--threads',type=int,default=1)
    a=p.parse_args()
    jobs=list(product(a.models,a.slope,a.mass,a.dy,a.reserve,a.phase,[a.off],a.floor_tau))
    assert jobs and min(a.phase)>=0. and max(a.phase)<1. and (not a.save or len(jobs)==1)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    meta=dict(cases=jobs,sha256=[hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in a.models],version=mj.__version__)
    a.out.with_suffix('.json').write_text(json.dumps(meta,indent=2))
    with a.out.with_suffix('.csv').open('w',newline='') as f:
        def write(stream):
            for i,z in enumerate(stream):
                if not i:
                    w=csv.DictWriter(f,fieldnames=list(z))
                    w.writeheader()
                w.writerow(z)
                f.flush()
                print(i+1,len(jobs),z['checkpoint'],z['at_s'],z['progress_m'],z['passed'],flush=True)
        if a.save:write([run(jobs[0],a.out.with_suffix('.npz'))])
        elif a.threads==1:write(map(run,jobs))
        else:
            with ProcessPoolExecutor(max_workers=a.threads) as pool:write(pool.map(run,jobs))
if __name__=='__main__':main()
