"""Paired rollouts of a deterministic actor across pre-specified disturbances.

No simulation state is reset after t=0; failures are permanently counted.
The lightweight test is an envelope screen. Physical audits run separately.
"""
import argparse, csv, json
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from .model import Scene
from .engine import Engine
from .task import make_task,Task
from .evaluate import policy

def setup(n,seed,scale=1.):
    rng=np.random.default_rng(seed)
    # Generate the *same* perturbations for each checkpoint. Row 0 is nominal.
    # Ball offset uses a gap on +X only to avoid deliberate initial penetration.
    dq=np.zeros((n,43))
    dv=np.zeros((n,41))
    dq[:,36]=rng.uniform(0.,.012,n)
    dq[:,37]=rng.uniform(-.020,.020,n)
    dq[:,7:36]=rng.normal(0.,.0015,(n,29)).clip(-.004,.004)
    dv[:,0:2]=rng.uniform(-.018,.018,(n,2))
    dv[:,35:37]=rng.uniform(-.018,.018,(n,2))
    return dq*scale,dv*scale

def physical_setup(n,seed,scale=1.,start='jitter'):
    """Matched sensitivity analyses. Position changes apply only at t=0.

    planted fixes both leg configurations while preserving arm, waist, ball
    and velocity perturbations. pose fixes all positions, still varying
    velocities, load and slope. Neither is a substitute for the jitter test.
    """
    dq,dv=setup(n,seed,scale)
    if start=='planted':dq[:,7:19]=0.
    elif start=='pose':dq.fill(0.)
    elif start!='jitter':raise ValueError(start)
    return dq,dv

def group(sc,task,actor,seconds,threads,n,seed,scale,required,ytol,reverse,stationary):
    cfg=replace(task,horizon=round(seconds/.02),load_weight=0.,slip_weight=0.,min_speed=0.)
    eng=Engine(sc,n,'cpu',threads=threads)
    p=make_task(eng,sc,cfg)
    p.reset_all(True)
    dq,dv=setup(n,seed,scale)
    dq[0]=0.
    dv[0]=0.
    if stationary:dv.fill(0.)
    eng.qpos.add_(torch.from_numpy(dq))
    eng.qvel.add_(torch.from_numpy(dv))
    init=eng.qpos.clone()
    q=eng.qpos
    live=torch.ones(n,dtype=torch.bool)
    def zeros():return torch.zeros(n,dtype=torch.float64)
    maximum,travel,lateral,rollback,age,crossing,zmin=[zeros() for _ in range(7)]
    zmin.fill_(10.)
    for i in range(cfg.horizon):
        _,done,to,info=p.step(actor(p.observe()),reset=False)
        s=q[:,36]-init[:,36]
        maximum[live]=torch.maximum(maximum,s)[live]
        travel[live]=s[live]
        rollback[live]=torch.maximum(rollback,maximum-s)[live]
        lateral[live]=torch.maximum(lateral,abs(q[:,37]))[live]
        zmin[live]=torch.minimum(zmin,q[:,2])[live]
        age[live]=(i+1)*.02
        crossing[live&(crossing==0)&(travel>=required)]=(i+1)*.02
        live&=(~done)|to
        if not torch.any(live):break
        # Any failed row is left out of the test permanently. Keep its simulator
        # input bounded while the other rows complete their requested horizon.
        if not live.all():
            eng.qpos[~live]=init[~live]
            eng.qvel[~live]=0.
            eng.qacc_warmstart[~live]=0.
    accepted=live&(travel>=required)&(lateral<=ytol)&(rollback<=reverse)
    rows=[]
    for j in range(n):
        rows.append(dict(id=j,seed=seed,slope=sc.slope,mass=sc.mass,dt=sc.dt,sole_tau=sc.sole_tau,
                        mu=sc.hand_mu,shape=sc.pad_shape,collision=sc.collision,stationary=stationary,
                        dx=dq[j,36],dy=dq[j,37],init_vx=dv[j,35],init_vy=dv[j,36],
                        init_body_vx=dv[j,0],init_body_vy=dv[j,1],joint_noise_rad=max(abs(dq[j,7:36])),
                        seconds=round(age[j].item(),4),x=travel[j].item(),max_y=lateral[j].item(),
                        rollback=rollback[j].item(),min_height=zmin[j].item(),
                        reached_s=crossing[j].item() or None,survived=bool(live[j]),ok=bool(accepted[j])))
    del p,eng
    return rows

@torch.inference_mode()
def main(a):
    torch.set_num_threads(1)
    ckpt,actor=policy(a.model)
    base=Scene(**ckpt['scene'])
    task=Task(**ckpt['task'])
    if a.branch:
        if not task.alternate:raise ValueError('No alternate')
        task=replace(task,branch=1)
    output=Path(a.out)
    output.parent.mkdir(exist_ok=True,parents=True)
    base=replace(base,dt=a.dt or base.dt,collision='shell' if a.shell else base.collision,
                 compliance=a.pad_tau or base.compliance,pad_shape=a.pad_shape or base.pad_shape,
                 sole_tau=a.sole_tau or base.sole_tau,ball_tau=a.ball_tau or base.ball_tau)
    params=[(s,w) for s in a.slope or [base.slope] for w in a.mass or [base.mass]]
    if a.cases:params=[tuple(map(float,v.split(','))) for v in a.cases]
    header=None
    output.with_suffix('.config.json').write_text(json.dumps(vars(a),indent=2))
    with output.with_suffix('.csv').open('w',newline='') as f:
        for slope,mass in params:
            sc=replace(base,slope=slope,mass=mass)
            # Keep reference, actor and its expected training configuration.
            if task.mode in ('chest','shoulder','back') and not task.motion and (slope!=base.slope or mass!=base.mass):
                raise ValueError('Static brace presets are tied to their training reset')
            rows=group(sc,task,actor,a.seconds,a.threads,a.n,a.seed,a.scale,a.goal,a.ylim,a.rollback,a.stationary)
            if header is None:
                header=csv.DictWriter(f,fieldnames=list(rows[0]))
                header.writeheader()
            header.writerows(rows)
            f.flush()
            print(slope,mass,'pass',sum(r['ok'] for r in rows),'survive',sum(r['survived'] for r in rows),'of',len(rows),
                  'nominal',round(rows[0]['x'],3),round(rows[0]['max_y'],3),
                  'median',round(float(np.median([x['x'] for x in rows])),3),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('out')
    ap.add_argument('--mass',nargs='+',type=float)
    ap.add_argument('--slope',nargs='+',type=float)
    ap.add_argument('--cases',nargs='+')
    for key,val in dict(n=9,threads=3,seed=20261217,seconds=24.,scale=1.,goal=6.,ylim=.25,rollback=.05).items():
        ap.add_argument('--'+key,default=val,type=type(val))
    ap.add_argument('--branch',type=int,choices=[0,1],default=0)
    ap.add_argument('--stationary',action='store_true')
    ap.add_argument('--shell',action='store_true')
    ap.add_argument('--pad-shape')
    for key in ('pad-tau','ball-tau','sole-tau','dt'):ap.add_argument('--'+key,type=float)
    main(ap.parse_args())
