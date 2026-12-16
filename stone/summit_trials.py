"""Native circular-crest evaluation. No training facets, no release resets.

Run one policy from time zero to the full horizon. Use a 500 Hz screen
before the costlier independent force, geometry and work audit.
"""
from .screen import Recording,actor_for,setup
from .model import build,Scene
from .hill import profile_for
from .task import make_task,Task
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from itertools import product
from hashlib import sha256
import csv,json,argparse
import torch
import numpy as np
import mujoco as mj

def metrics(m,s,q,v,f,tau,dt,done):
    tail=round(1./dt)
    n=len(f)
    assert len(q)==len(v)==n+1 and len(tau)==n
    assert m.nu==29 and m.neq==0 and not any(m.body_mocapid>=0)
    assert s.g.top=='arc' and s.g.high_deg>=s.g.initial_deg>=5.
    a=s.end-s.g.bend*5./s.g.high_deg
    x0,rot=s.frame(a)
    xyz=q[:,36:39]
    slope=(xyz[:-1]-x0)@rot[:,0]<=0.
    station=(xyz-s.last)@s.tangent
    first=np.where(station>=0.)[0]
    ball_on=float(dt*first[0]) if len(first) else None
    path=xyz@s.tangent
    towards=float(np.max(np.maximum.accumulate(path)-path))
    lateral=float(np.max(abs(xyz[:,1])))
    rise=float(-(xyz[-1]-xyz[0])@m.opt.gravity/9.81)
    support=f[:,22:24]
    feet=support.sum(1)
    pad=f[:,:18].reshape(n,2,9).sum(2)
    hands=pad.max(1)
    loaded=np.flatnonzero(hands>1.)
    letgo=round((1+loaded[-1])*dt,4) if len(loaded) else None
    start=int(loaded[-1])+1 if len(loaded) else n
    after=float(station[-1]-station[start])
    catch=np.flatnonzero(hands>=10.)
    catch=int(catch[0]) if len(catch) else n
    locked=slope.copy()
    locked[:catch]=False
    d=mj.MjData(m)
    ids=np.array([m.geom(k+'_foot').id for k in ('left','right')])
    rear=1.e10
    for pose in q[-tail-1:]:
        d.qpos[:]=pose
        mj.mj_kinematics(m,d)
        for i in ids:
            b=m.geom_bodyid[i]
            r=d.xmat[b].reshape(3,3)
            g=np.empty(9)
            mj.mju_quat2Mat(g,m.geom_quat[i])
            center=d.xpos[b]+r@m.geom_pos[i]
            gap=(center-s.last)@s.tangent-abs(s.tangent@r@g.reshape(3,3))@m.geom_size[i]
            rear=min(rear,gap)
    vtail=v[-tail-1:]
    def vmax(seg):return float(np.linalg.norm(vtail[:,seg],axis=1).max())
    ball=vmax(slice(35,38))
    body=vmax(slice(0,3))
    spin=vmax(slice(38,41))
    joint_min=float(np.minimum(q[:,7:36]-m.jnt_range[1:30,0],m.jnt_range[1:30,1]-q[:,7:36]).min())
    knee=float(q[:,[10,16]].min())
    ratio=abs(tau)/m.jnt_actfrcrange[1:30,1]
    idx=ratio.argmax()
    hit_t,hit_j=np.unravel_index(idx,ratio.shape)
    sat_ms=round(1000.*dt*np.sum(ratio.max(1)>=.9999),3)
    all_other=f[:,[18,19,20,21,28,29]].sum(1)
    work=float(dt*np.maximum(tau*.5*(v[:-1,6:35]+v[1:,6:35]),0.).sum())
    stable=bool(done and station[-1]>.72 and rear>.1 and ball<.005 and body<.005 and spin<.015 and
                hands[-tail:].max()<1. and support[-tail:].min()>20.)
    path_ok=bool(stable and toward_ok(towards,lateral) and joint_min>0. and knee>.15 and
                all_other.max()<1.e-5 and f[:,27].min()>10. and feet.min()>10.)
    strict=bool(path_ok and slope.any() and hands[slope].min()>=10.)
    engaged=bool(path_ok and locked.any() and hands[locked].min()>=10. and catch*dt<=.05)
    return dict(seconds=round(n*dt,5),horizon=bool(done),deck_s=ball_on,rise_m=rise,
           beyond_m=float(station[-1]),sole_beyond_m=float(rear),release_s=letgo,coast_m=after,
           rollback_horizontal_m=towards,lateral_m=lateral,min_joint_gap_rad=joint_min,knee_min_rad=knee,
           sole_min_N=float(feet.min()),sole_each_tail_min_N=float(support[-tail:].min()),ball_min_N=float(f[:,27].min()),
           other_peak_N=float(all_other.max()),hand_first_ms=round(catch*dt*1000.,3),
           hand_min_N=float(hands[slope].min()),hand_under10_ms=round(dt*1000.*np.sum((hands<10.)&slope),3),
           hand_tail_peak_N=float(hands[-tail:].max()),sat_ms=sat_ms,peak=float(ratio.max()),
           peak_joint=m.joint(1+int(hit_j)).name,peak_s=float(hit_t*dt),
           ball_mps=ball,body_mps=body,spin_rad_s=spin,work_J=work,
           stable=stable,path=path_ok,loaded=strict,engaged=engaged,clean=bool(strict and not sat_ms),
           checksum=sha256(q[:-1].tobytes()).hexdigest())

def toward_ok(rollback,lateral):
    return rollback<.02 and lateral<.1

@torch.inference_mode()
def trial(item):
    name,mass,resist,seed,reserve=item
    record,net=actor_for(name)
    scene=Scene(**record['scene'])
    cfg=Task(**record['task'])
    if reserve is not None:cfg.reserve=reserve
    assert scene.course.get('kind')=='arc_crest' and 'warp_training' not in scene.course
    s=profile_for(scene.course)
    test=replace(scene,mass=mass,rolling=.001*resist,dt=.002,collision='shell',sole_tau=.006,ball_tau=.016)
    m=build(test)
    r=Recording(m,test.dt,cfg.horizon)
    p=make_task(r,scene,cfg)
    p.reset_all(True)
    if seed>0:
        dq,dv=setup(2,seed)
        r.d.qpos[:]+=dq[1]
        r.d.qvel[:]+=dv[1]
    assert cfg.horizon==p.frames
    for t in range(cfg.horizon):
        _,stop,end,_=p.step(net(p.observe()),reset=False)
        if stop.item():break
    done=bool(end.item() and t+1==cfg.horizon)
    out=metrics(m,s,*r.finish(),test.dt,done)
    return dict(checkpoint=Path(name).stem,steps=record['steps'],motion=cfg.motion,mass=mass,
                rolling_mm=resist,seed=seed,reserve=cfg.reserve,**out)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('models',nargs='+')
    p.add_argument('--mass',type=float,nargs='+',default=[29.,30.,31.])
    p.add_argument('--rolling',type=float,nargs='+',default=[13.,15.,17.])
    p.add_argument('--reserve',type=float,nargs='+',default=[None])
    p.add_argument('--seeds',type=int,nargs='+',default=[0])
    p.add_argument('--threads',type=int,default=2)
    o=p.parse_args()
    assert all(z>0. for z in o.mass+o.rolling)
    o.out.parent.mkdir(parents=True,exist_ok=True)
    jobs=list(product(o.models,o.mass,o.rolling,o.seeds,o.reserve))
    meta=dict(cases=jobs,sha256=[sha256(Path(k).read_bytes()).hexdigest() for k in o.models],version=mj.__version__)
    j=o.out.with_suffix('.json')
    if j.exists():assert json.loads(j.read_text())==json.loads(json.dumps(meta))
    else:j.write_text(json.dumps(meta,indent=2))
    print('Native crest evaluation',len(jobs),flush=True)
    out=o.out.with_suffix('.csv')
    with ProcessPoolExecutor(max_workers=o.threads) as pool,out.open('w',newline='') as f:
        for i,z in enumerate(pool.map(trial,jobs)):
            if not i:
                w=csv.DictWriter(f,fieldnames=list(z))
                w.writeheader()
            w.writerow(z)
            f.flush()
            print(i+1,len(jobs),z['checkpoint'],z['seconds'],z['stable'],z['loaded'],z['sat_ms'],flush=True)
if __name__=='__main__':main()
