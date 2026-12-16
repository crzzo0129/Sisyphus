"""Execute one or two residual actors on a fixed, physically curved incline."""
from pathlib import Path
import json, math, argparse
from dataclasses import asdict,replace
import torch
import numpy as np
from .model import Scene
from .engine import Single
from .task import Push,Task
from .evaluate import policy
from .hill import Grade,make,chart,arc

def simulate(a,lo,hi=None):
    saved,actor=policy(lo)
    sc=Scene(**saved['scene'])
    task=Task(**saved['task'])
    if hi:
        high,actor2=policy(hi)
        ref2=Task(**high['task'])
        if any(getattr(ref2,k)!=getattr(task,k) for k in ('mode','motion','period','smooth','action_scale','prior')):
            raise ValueError('incompatible actor priors')
    sc=replace(sc,slope=a.slope,mass=a.mass,dt=a.dt,hand_mu=a.mu,sole_tau=a.sole_tau,
               ball_tau=.016,compliance=.0186445,pad_shape='tile',collision='shell')
    cfg=replace(task,horizon=round(a.seconds/.02),load_weight=0.,slip_weight=0.,min_speed=0.)
    grade=Grade(initial_deg=a.slope,final_deg=a.top,start=a.start,length=a.length,
                chords=a.faces,high=max(24.,a.seconds*.8),kind='planes')
    m,surf=make(sc,grade)
    e=Single(m,sc.dt)
    p=Push(e,sc,cfg)
    p.reset_all(True,a.dy)
    d=e.d
    d.qpos[36]+=a.dx
    first=arc(surf,d.qpos[36:39],sc.radius)
    states=[]
    if a.out:
        def record(d):
            states.append((d.time,d.qpos.copy(),d.qvel.copy(),d.ctrl.copy()))
        e.callback=record
    progress=[0.]
    lateral=[abs(a.dy)]
    angles=[]
    reason='horizon'
    pose=p.refq[0,2].item()
    for i in range(cfg.horizon):
        q,v,sp,sb,ang=chart(surf,d.qpos,d.qvel,a.where,a.frame)
        if i:
            p.velocity_ema.mul_(.88).add_(.12*float(v[35]))
        local=a.slope+math.degrees(ang)
        angles.append(a.slope+math.degrees(surf.angle(sb)))
        obs=p.observe(torch.from_numpy(q)[None],torch.from_numpy(v)[None])
        y=actor(obs)
        if hi:
            t=np.clip((local-(a.blend_low or a.slope))/((a.blend_high or a.top)-(a.blend_low or a.slope)),0.,1.)
            if a.smoothstep:t=t*t*(3.-2.*t)
            y=(1.-t)*y+t*actor2(obs)
        p.apply(y)
        p.phase=(p.phase+1)%p.loopsteps
        p.cnt+=1
        x=arc(surf,d.qpos[36:39],sc.radius)-first
        progress.append(x)
        lateral.append(abs(d.qpos[37]))
        if not np.isfinite(d.qpos).all():reason='nonfinite'
        elif abs(q[2]-pose)>.18 and a.frame!='fixed':reason='pelvis'
        elif abs(d.qpos[37])>.60 or abs(d.qpos[1])>.66:reason='lateral'
        elif max(progress)-x>.38:reason='rollback'
        elif abs(q[36]-q[0])>1.75:reason='loss'
        elif a.goal and x>=a.goal:reason='goal'
        if reason!='horizon':break
    p0=np.array(progress)
    y0=arc(surf,d.qpos[:3],q[2])
    row=dict(actors=[Path(x).stem for x in (lo,hi) if x],reason=reason,frame=a.frame,where=a.where,slope=a.slope,top=a.top,
             mass=a.mass,mu=a.mu,faces=a.faces,sec=round(d.time,4),distance=round(progress[-1],6),
             lateral=round(max(lateral),6),rollback_mm=round(1e3*(np.maximum.accumulate(p0)-p0).max(),5),
             final_angle=round(angles[-1],3),past_end=round(y0-(surf.end-surf.delta*q[2]),5))
    if a.out:
        out=Path(a.out)
        out.parent.mkdir(exist_ok=True,parents=True)
        meta=dict(scene=asdict(sc),task=asdict(task),grade=asdict(grade),traverse=vars(a),rollout=row)
        t,q,v,u=map(np.asarray,zip(*states))
        np.savez_compressed(out.with_suffix('.npz'),t=t,qpos=q,qvel=v,ctrl=u,meta=json.dumps(meta),
                            grade_ball=np.repeat(angles,e.dec),qpos_final=d.qpos,qvel_final=d.qvel)
        out.with_suffix('.summary.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(row),flush=True)
    return row

def parser():
    ap=argparse.ArgumentParser()
    ap.add_argument('lo')
    ap.add_argument('hi',nargs='?')
    ap.add_argument('--out')
    ap.add_argument('--frame',choices=['local','fixed','split'],default='local')
    for k,v in dict(slope=12.,top=15.,mass=30.,mu=.35,sole_tau=.006,dt=.002,start=2.15,length=3.2,faces=16,where=.15,
                    seconds=36.,goal=0.,blend_low=0.,blend_high=0.,dy=0.,dx=0.).items():
        ap.add_argument('--'+k.replace('_','-'),type=type(v),default=v)
    ap.add_argument('--smoothstep',action='store_true')
    return ap

if __name__=='__main__':
    a=parser().parse_args()
    torch.set_num_threads(1)
    with torch.inference_mode():simulate(a,a.lo,a.hi)
