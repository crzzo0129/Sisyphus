"""Deterministic native CPU evaluation, including the complete simulation state."""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import torch
from dataclasses import asdict
from .model import Scene, build
from .task import Task, make_task
from .train import mlp
from .engine import Single

def policy(fn):
    saved=torch.load(fn,map_location='cpu',weights_only=True)
    actor=mlp(saved['obs_dim'],saved['width'],29,.02)
    actor.load_state_dict({k[6:]:v.float() for k,v in saved['model'].items() if k.startswith('actor.')})
    actor.eval()
    ref=Path(__file__).with_name('reference.json').read_bytes().replace(b'\r\n',b'\n')
    if saved['reference_sha256'] not in (hashlib.sha256(ref).hexdigest(),hashlib.sha256(ref.replace(b'\n',b'\r\n')).hexdigest()):
        raise RuntimeError('reference.json differs from policy reference')
    if saved.get('motion_sha256'):
        path=Path(__file__).with_name('cycle_'+saved['task']['motion']+'.json')
        if hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=saved['motion_sha256']:
            raise ValueError('Motion hash mismatch')
    if saved.get('alternate_sha256'):
        path=Path(__file__).with_name('cycle_'+saved['task']['alternate']+'.json')
        if hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=saved['alternate_sha256']:
            raise ValueError('Alternate motion hash mismatch')
    return saved,actor

def export(saved,dest):
    out={k:v for k,v in saved.items() if k not in ('optimizer','args','model')}
    out['model']={k:v for k,v in saved['model'].items() if k.startswith('actor.')}
    torch.save(out,dest)

@torch.inference_mode()
def rollout(saved,actor,seconds=18.,phase=0.,dy=0.,dx=0.,slope=None,mass=None,dt=None,
            out=None,do_audit=False,noise=0.,seed=0,overrides=None,shoulder_gate=None,deck_gains=None,deck_start=70.4,deck_blend=.08,knee_gain=0.,preview_N=0.):
    scene=Scene(**saved['scene'])
    cfg=Task(**saved['task'])
    train_slope,train_mass=scene.slope,scene.mass
    # Keep task and initialization fixed during all perturbations.
    from dataclasses import replace
    sim=replace(scene,slope=slope or scene.slope,mass=mass or scene.mass,dt=dt or scene.dt)
    if overrides:sim=replace(sim,**overrides)
    cfg.horizon=max(1,round(seconds*50))
    cfg.start_phase=phase
    m=build(sim)
    eng=Single(m,sim.dt,pressure=bool(cfg.load_weight))
    env=make_task(eng,scene,cfg)
    env.reset_all(True,dy)
    if deck_gains:
        from .deck import Deck
        if phase or not getattr(env,'summit',False):raise ValueError('deck control requires a summit from rest')
        deck=Deck(m,deck_gains,cfg.motion,deck_start,deck_blend)
        eng.target_filter=deck.command
    guard=None
    if knee_gain or preview_N:
        from .reflex import Reflex
        if deck_gains or not getattr(env,'summit',False):raise ValueError("Reflex requires one summit policy")
        guard=Reflex(eng,sim,knee_gain,preview_N,cfg.reserve)
        eng.target_filter=guard.command
    eng.d.qpos[36]+=dx
    rng=np.random.default_rng(seed)
    if noise:
        eng.d.qpos[7:36]+=rng.normal(0,noise,29)
    initial=eng.d.qpos.copy()
    states=[]
    if out:
        def record(d):
            states.append((d.time,d.qpos.copy(),d.qvel.copy(),d.ctrl.copy()))
        eng.callback=record
    gate=None
    if shoulder_gate is not None:
        from .supervise import ShoulderWindow
        gate=ShoulderWindow(env,shoulder_gate)
    hist=[]
    for step in range(cfg.horizon):
        if gate:gate.observe(env)
        mu=actor(env.observe())
        rew,stop,to,info=env.step(mu,reset=False)
        hist.append(eng.d.qpos.copy())
        if stop.item(): break
    q=np.array(hist)
    x=q[:,36]-initial[36]
    row=dict(trained_steps=saved['steps'],mode=cfg.mode,phase=phase,mass=sim.mass,slope=sim.slope,
            dt=sim.dt,dy=dy,dx=dx,noise_rad=noise,seed=seed,
            seconds=round(eng.d.time,5),horizon=bool(to.item()),progress_m=round(float(x[-1]),6),
            peak_progress_m=round(float(x.max()),6),max_y_m=round(float(abs(q[:,37]).max()),6),
            distance_body_m=round(float(q[-1,0]-initial[0]),6),
            peak_rollback_m=round(float((np.maximum.accumulate(x)-x).max()),6),
            s3_time=float((np.argmax(x>=3)+1)*.02) if x.max()>=3 else None)
    if deck_gains:
        row['deck_control']=dict(start=deck_start,blend=deck_blend,
                                 gain_sha256=hashlib.sha256(Path(deck_gains).read_bytes()).hexdigest())
    if guard:row['reflex']=guard.stats()
    if gate:
        row['shoulder_gate']=gate.summary()
        if gate.choice:cfg.branch=gate.choice['branch']
    grade=None
    if sim.course:
        from .model import course_grade
        from .hill import terrain_metrics
        grade=course_grade(sim)
        progress,height,finish=terrain_metrics(grade,np.vstack((initial,q[:-1])),q[-1],sim.radius)
        row.update(arc_m=round(float(progress[-1]),6),rise_m=round(float(height),6),final_slope=round(finish,4))
    if out:
        p=Path(out)
        p.parent.mkdir(parents=True,exist_ok=True)
        meta=dict(scene=asdict(sim),rollout=row,task=asdict(cfg),train_slope=train_slope,train_mass=train_mass)
        if grade:meta['grade']=grade
        t,q,v,u=map(np.asarray,zip(*states))
        np.savez_compressed(p.with_suffix('.npz'),t=t,qpos=q,qvel=v,ctrl=u,meta=json.dumps(meta),
                            qpos_final=eng.d.qpos,qvel_final=eng.d.qvel)
        p.with_suffix('.summary.json').write_text(json.dumps(meta,indent=2))
        if do_audit:
            from .audit import audit
            audit(m,dict(qpos=q,qvel=v,ctrl=u),p.parent/(p.stem+'_audit'),sim.slope)
    return row

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('checkpoints',nargs='+')
    ap.add_argument('--seconds',type=float,default=18.)
    ap.add_argument('--out')
    ap.add_argument('--export')
    ap.add_argument('--shoulder-gate',type=float)
    ap.add_argument('--deck-gains')
    ap.add_argument('--deck-start',type=float,default=70.40)
    ap.add_argument('--deck-blend',type=float,default=.08)
    ap.add_argument('--knee-gain',type=float,default=0.)
    ap.add_argument('--preview-N',type=float,default=0.)
    ap.add_argument('--leg-odometry',action='store_true')
    ap.add_argument('--reserve',type=float)
    ap.add_argument('--hull',type=int)
    ap.add_argument('--single-ccd',action='store_true')
    ap.add_argument('--lateral-power',type=int,choices=range(5))
    ap.add_argument('--branch',choices=[0,1],type=int,default=0)
    ap.add_argument('--phase',nargs='+',type=float,default=[0.])
    for k in ['slope','mass','dt']:
        ap.add_argument('--'+k,type=float)
    for k in ['dy','dx','noise']:
        ap.add_argument('--'+k,type=float,default=0.)
    ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--audit',action='store_true')
    ap.add_argument('--shell',action='store_true')
    ap.add_argument('--pad-shape',choices=('sphere','tile'))
    ap.add_argument('--sole-tau',type=float)
    ap.add_argument('--ball-tau',type=float)
    ap.add_argument('--body-tau',type=float)
    ap.add_argument('--shear-tau',type=float)
    ap.add_argument('--pad-tau',type=float)
    ap.add_argument('--hand-mu',type=float)
    ap.add_argument('--shoe-mu',type=float)
    ap.add_argument('--rolling-mm',type=float,help='sphere to ground rolling friction length, mm')
    args=ap.parse_args()
    torch.set_num_threads(1)
    for fn in args.checkpoints:
        s,actor=policy(fn)
        if args.export:
            assert len(args.checkpoints)==1
            export(s,args.export)
        if args.seconds<=0: continue
        if args.leg_odometry:
            if s['task']['inputs']!='robot':raise ValueError('This experiment requires a robot-only actor')
            s['task']['inputs']='kinematic'
        if args.reserve is not None:
            if s['task']['mode']!='transfer':raise ValueError('Requires a transfer actor')
            s['task']['reserve']=args.reserve
        if args.lateral_power is not None:
            if s['task']['inputs']!='kinematic':raise ValueError('requires kinematic inputs')
            s['task']['lateral_power']=args.lateral_power
        if args.branch:
            if not s['task'].get('alternate'):raise ValueError('No alternate')
            s['task']['branch']=args.branch
        for phase in args.phase:
            out=args.out
            if out: assert len(args.phase)==len(args.checkpoints)==1
            overrides={k:getattr(args,k) for k in ('hand_mu','shoe_mu','sole_tau','body_tau','shear_tau','ball_tau','pad_shape') if getattr(args,k)!=None}
            if args.rolling_mm is not None:
                if not 0.<=args.rolling_mm<100.:raise ValueError('invalid rolling length')
                overrides['rolling']=.001*args.rolling_mm
            if args.hull:
                from .crest_scene import hull_course
                if args.single_ccd:raise ValueError("Change only one contact parameter at a time")
                overrides['course']=hull_course(s['scene']['course'],args.hull)
            if args.single_ccd:
                g=s['scene']['course']
                if not g or g.get('kind')!='arc_crest':raise ValueError('Need a native crest')
                overrides['course']=dict(g,single_ccd=True)
            if args.shell: overrides['collision']='shell'
            if args.pad_tau:overrides['compliance']=args.pad_tau
            result=rollout(s,actor,args.seconds,phase,args.dy,args.dx,args.slope,args.mass,args.dt,out,args.audit,args.noise,args.seed,overrides,args.shoulder_gate,args.deck_gains,args.deck_start,args.deck_blend,args.knee_gain,args.preview_N)
            print(json.dumps(result),flush=True)
if __name__=='__main__':main()
