"""Compare the touchdown gauge with explicit point Jacobians on sampled reference states.

The policy sees none of these channels. Native and CUDA use the same chord
model for the short checks. Full native rollouts are verified separately on the original terrain.
"""
from dataclasses import replace
import argparse
import numpy as np
import torch
import mujoco as mj
from .model import build
from .test_course import pair
from .pressure import CpuGauge
from .screen import Meter

def reference(m,d):
    foot=[m.geom(side+'_foot').id for side in ('left','right')]
    ground={k for k in range(m.ngeom) if m.geom(k).name=='floor' or m.geom(k).name.startswith('grade_')}
    j=np.empty((3,m.nv))
    value=np.zeros(2)
    status=np.zeros((2,3))
    f=np.empty(6)
    for k,c in enumerate(d.contact):
        a,b=c.geom
        if c.efc_address<0:continue
        if a in ground and b in foot:i=foot.index(b);direction=1.
        elif b in ground and a in foot:i=foot.index(a);direction=-1.
        else:continue
        mj.mj_contactForce(m,d,k,f)
        if f[0]<=.0:continue
        mj.mj_jac(m,d,j,None,c.pos,m.geom_bodyid[foot[i]])
        vn=float(direction*c.frame[:3]@(j@d.qvel))
        value[i]+=f[0]*max(0.,-vn)
        status[i]+=np.array([f[0],f[0]*vn,1.])
    return value,status

def check_local(m,x,v,u,steps):
    a=CpuGauge(m,1)
    b=Meter(m,1)
    data=mj.MjData(m)
    store=np.empty(31)
    rows=[]
    for k in steps:
        data.qpos[:]=x[k];data.qvel[:]=v[k];data.ctrl[:]=u[k]
        data.qacc_warmstart.fill(0.)
        mj.mj_forward(m,data)
        a.out.fill(0.)
        a.sense(m,data,0)
        b.observe(data,0,store)
        np.testing.assert_allclose(a.out,b.out,rtol=3.e-6,atol=1.e-4)
        val,details=reference(m,data)
        np.testing.assert_allclose(val,b.out[0,0,27:29],rtol=5.e-6,atol=1.e-5)
        rows.append([int(k),*val.tolist(),details[:,0].sum()])
    print('Explicit Jacobian and both gauge implementations agree:',len(rows),'frames')
    print('Peak normal approach power',round(max(sum(r[1:3]) for r in rows),3),'W')
    return rows

def reproduce_gpu(gpu):
    """Independently reduce the stored Warp contact rows after the last substep."""
    d=gpu.d
    c=d.contact
    n=int(gpu.ncon[0])
    contacts=c.geom.numpy()[:n]
    world=c.worldid.numpy()[:n]
    idx=c.efc_address.numpy()[:n,0]
    force=d.efc.force.numpy()
    speed=d.efc.vel.numpy()
    k=np.zeros((gpu.n,2))
    label=np.array([obj==0 for obj in gpu.m.geom_bodyid])
    for j,side in enumerate(('left','right')):
        g=gpu.m.geom(side+'_foot').id
        a,b=contacts.T
        take=(((a==g)&label[b])|((b==g)&label[a]))&(idx>=0)&(idx<force.shape[1])
        row=world[take],idx[take]
        np.add.at(k[:,j],row[0],np.maximum(0.,force[row])*np.maximum(0.,-speed[row]))
    np.testing.assert_allclose(k,gpu.gauge.force[:,-1,27:].cpu().numpy(),rtol=3.e-6,atol=2.e-5)
    return k.max()

def check(name,n,strict=False):
    from .engine import Engine,Single
    from .task import make_task
    from .crest_scene import training_facets
    scene,cfg=pair(name)
    if scene.course['kind']=='arc_crest':scene=training_facets(scene)
    cfg=replace(cfg,touchdown=.82)
    m=build(scene)
    from .motion import read
    z=read(name)
    steps=np.unique(np.linspace(0,len(z['q'])-1,480).astype(int))
    rows=check_local(m,np.asarray(z['q']),np.asarray(z['v']),np.asarray(z['u']),steps)
    if not n:return
    cpu=Single(m,scene.dt,pressure=True)
    gpu=Engine(scene,n,'cuda',pressure=True)
    p,q=make_task(cpu,scene,cfg),make_task(gpu,scene,cfg)
    highest=sorted(rows,key=lambda r:sum(r[1:3]),reverse=True)[:12]
    errors=[]
    for step in [r[0] for r in highest]:
        cfg.start_phase=(step+.05)/len(z['q'])
        p.reset_all(True)
        q.reset_all(True)
        assert q.phase[0].item()==p.phase[0].item()
        left=p.step(torch.zeros(1,29),False)[0]
        right=q.step(torch.zeros(n,29,device='cuda'),False)[0]
        real=cpu.gauge.force[:,:,27:].numpy()
        test=gpu.gauge.force[:,:,27:].cpu().numpy()
        same=abs(real[:,:1]-test[:,:1]).max()
        direct=reproduce_gpu(gpu)
        errors.append([float(abs(real-test).max()),float(abs(left-right.cpu()).max()),float(real.max()),
                       float(same),float(direct),float(abs(real.sum(1)-test.sum(1)).max()*scene.dt)])
        print(step,'substep W',np.abs(real-test).max((0,2)).round(3).tolist(),'same-state',round(float(same),4))
        assert gpu.check() and np.isfinite(test).all()
    dv,dr,pk,first,direct,work=np.max(errors,axis=0)
    print('Warp peak errors in W and reward, CPU peak in W:',dv,dr,pk)
    print('matched first-step error W, direct last W max, integrated error J:',first,direct,work)
    stable=dv<max(3.,.05*pk)
    print('Whole 20 ms pointwise check at 5% of CPU peak:',stable)
    # The first substep starts from the same reference. Later substeps
    # integrate independently, so we report their divergence separately.
    assert pk>1. and first<max(3.,.05*pk) and dr<.1 and work<.05
    if strict:assert stable,'20 ms pointwise force-power mismatch'

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--name',default='soft17')
    ap.add_argument('--gpu',type=int,default=0)
    ap.add_argument('--strict',action='store_true')
    args=ap.parse_args()
    torch.set_num_threads(1)
    check(args.name,args.gpu,args.strict)
