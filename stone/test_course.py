"""Check the ramp geometry, observation masks and cross-backend pressure sensors."""
from dataclasses import replace
import argparse
import numpy as np
import torch
from .model import Scene,build
from .motion import read
from .task import Task,make_task
from .engine import Engine,Single
from .pressure import label_map

def pair(name):
    z=read(name)
    cfg=Scene(head=z['meta']['head'],torso_mesh=True,vest=z['meta']['vest'],matched=True,slope=z['meta']['slope'],mass=z['meta']['mass'],dt=.002,
              hand_mu=.28,body_mu=.18,pad_shape='tile',compliance=.018644495991675683,
              sole_tau=.006,ball_tau=.016,shear_tau=.15,body_tau=.018,iterations=10,
              course=z['meta']['grade'])
    task=Task(mode='transfer',motion=name,load_weight=1.2,contact_slip=5.,horizon=len(z['q']),period=.76)
    return cfg,task

def check(name='ramp16',n=0):
    torch.set_num_threads(1)
    cfg,task=pair(name)
    if n and cfg.course.get('kind')=='arc_crest':
        from .crest_scene import training_facets
        cfg=training_facets(cfg)
        print('Both engines use the training ground for this check',cfg.course['warp_training'])
    if cfg.course.get('kind')=='arc_crest':task.landing=1.
    cpu=Single(build(cfg),cfg.dt,True)
    labels=label_map(cpu.m)
    crest=cfg.course.get('kind')=='arc_crest'
    expected=len(cfg.course['shapes']) if crest else cfg.course['chords']+2
    assert int((labels<0).sum())==expected
    a=make_task(cpu,cfg,task)
    a.reset_all(True)
    # Change every coordinate withheld from each actor. No masked channel may leak.
    for mode in ['robot','inertial','tactile','kinematic']:
        task.inputs=mode
        a=make_task(cpu,cfg,task)
        a.reset_all(True)
        if mode=='tactile':
            a.step(torch.zeros(1,29),False)
            assert float(a.touch.abs().sum())>0
        x=a.observe().clone()
        q,v=cpu.qpos.clone(),cpu.qvel.clone()
        q[:,36:]+=1.
        v[:,35:]+=1.
        a.velocity_ema+=1.
        if mode!='robot':
            q[:,:3]+=1.
            v[:,:3]+=1.
        assert torch.equal(x,a.observe(q,v)),mode
    if crest:
        # Repeat the masking test before, during, and after the release fade.
        # The asymmetric critic must exactly reproduce a full-state actor input.
        st=replace(task,inputs='kinematic',lateral_power=4,deck_weight=1.15)
        ft=replace(st,inputs='full')
        e=make_task(cpu,cfg,st)
        f=make_task(Single(cpu.m,cfg.dt,True),cfg,ft)
        for t in (0,e.relax-1,e.relax+1,e.relax+17,e.relax+34,e.last-1):
            st.start_phase=ft.start_phase=t/e.frames
            e.reset_all(True);f.reset_all(True)
            assert e.phase.item()==t
            assert torch.equal(f.observe(),e.observe(privileged=True))
            x=e.observe().clone()
            q,v=cpu.qpos.clone(),cpu.qvel.clone()
            q[:,:3]+=3.;q[:,36:]-=2.
            v[:,:3]-=4.;v[:,35:]+=5.
            e.velocity_ema+=1.
            assert torch.equal(x,e.observe(q,v)),t
            assert not torch.equal(x,e.observe(q,v,privileged=True))
        print('summit release and privileged observation checks pass')
    task.inputs='full'
    a=make_task(cpu,cfg,task)
    print('observation masks pass',a.obs_dim,'geometry',cpu.m.ngeom,'pairs',cpu.m.npair)
    if n:
        gpu=Engine(cfg,n,'cuda',pressure=True)
        b=make_task(gpu,cfg,task)
    probes=[0.,.24,.45,.53,.61,.76,.85,.96]
    if cfg.vest and crest:probes.extend([.215,.229,.261,.294,.315,.331,.349])
    for phase in probes:
        task.start_phase=phase
        a.reset_all(True)
        r1=a.step(torch.zeros(1,29),False)[0]
        p1=cpu.gauge.force.numpy()
        foot=p1[0,:,22:24].sum(-1)
        print('phase',phase,'foot',foot.mean(),'N, loads',p1[0,:,0:18].sum(-1).mean(),p1[0,:,19].mean())
        assert foot.mean()>40.
        if n:
            b.reset_all(True)
            r2=b.step(torch.zeros(n,29,device='cuda'),False)[0]
            p2=gpu.gauge.force.cpu().numpy()
            qe=np.abs(gpu.qpos.cpu().numpy()-cpu.qpos.numpy()).max()
            re=float((r2.cpu()-r1).abs().max())
            print('abs CPU/GPU',qe,re,'force',np.abs(p1-p2).max(),'candidates/world',float(gpu.ncandidates[0])/n)
            assert gpu.check()
            assert qe<.0015 and re<.05
    if n:
        task.inputs='kinematic'
        a,b=make_task(cpu,cfg,task),make_task(gpu,cfg,task)
        for phase in (0.,.39,.57,.78):
            task.start_phase=phase
            a.reset_all(True)
            b.reset_all(True)
            for k in range(4):
                a.step(torch.zeros(1,29),False)
                b.step(torch.zeros(n,29,device='cuda'),False)
            de=abs(a.estimate.delta-b.estimate.delta.cpu()).max().item()
            ve=abs(a.estimate.rate-b.estimate.rate.cpu()).max().item()
            print('leg odometry',phase,de,ve)
            assert de<.0015 and ve<.06 and gpu.check()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--name',default='ramp16')
    p.add_argument('--gpu',type=int,default=0)
    a=p.parse_args()
    check(a.name,a.gpu)
