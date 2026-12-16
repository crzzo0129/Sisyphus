"""Check kinematics, masked observations and the no-slip reference identity."""
import numpy as np
from dataclasses import replace
import torch
import mujoco as mj
from .test_course import pair
from .leg_state import Legs
from .task import make_task
from .engine import Single
from .model import build

def test():
    torch.set_num_threads(1)
    sc,task=pair('ramp16')
    cfg=replace(task,inputs='kinematic',alternate='hands16')
    m=build(sc)
    d=mj.MjData(m)
    env=make_task(Single(m,sc.dt,True),sc,cfg)
    env.reset_all(True)
    q=env.refq[::11].double()
    leg=Legs(m,'cpu',torch.float64)
    est=leg.offsets(q).numpy()
    ms=[]
    for i,a in enumerate(q.numpy()):
        d.qpos[:]=a
        mj.mj_fwdPosition(m,d)
        for j,key in enumerate(['left_foot','right_foot']):
            f=d.geom(key)
            sole=f.xpos-f.xmat.reshape(3,3)[:,2]*m.geom(key).size[2]
            ms.append(abs(sole-d.qpos[:3]-est[i,j]).max())
    print('Max error against MuJoCo in meters',max(ms))
    assert max(ms)<1e-6
    expected=leg.offsets(q)
    altered=q.clone()
    altered[:,0:3]=1e3
    altered[:,19:]=20.
    assert torch.equal(expected,leg.offsets(altered))
    with torch.no_grad():
        w=env.estimate
        ids=torch.arange(0,env.last)
        # Nominal data give exactly zero correction.
        w.error=torch.zeros(len(ids),2,3)
        w.delta=torch.zeros(len(ids),3)
        w.update(env.refq[ids+1],ids,ids+1)
        assert float(w.delta.abs().max())<1e-5 and float(w.rate.abs().max())<1.e-4
        a=make_task(Single(m,sc.dt,True),sc,cfg)
        a.reset_all(True)
        q=a.eng.qpos
        for k in range(120):
            a.step(torch.zeros(1,29),False)
            v=a.eng.qvel
            qfake,vfake=q.clone(),v.clone()
            qfake[:,:3]=999
            qfake[:,36:43]=999
            vfake[:,:3]=-999
            vfake[:,35:]=-999
            real=a.observe()
            teacher=a.observe(privileged=True)
            assert not torch.equal(teacher,a.observe(qfake,vfake,privileged=True))
            assert torch.equal(real,a.observe())
            a.velocity_ema.zero_()
            a.start.fill_(-999)
            assert torch.equal(real,a.observe(qfake,vfake))
    print('All masked channels and open-loop measurements unaffected by translation or sphere state')

if __name__=='__main__':test()
