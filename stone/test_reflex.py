"""The privileged preview must leave the plant and the actor unchanged."""
import mujoco as mj
import numpy as np
import torch
from dataclasses import replace
from .test_course import pair
from .model import build
from .task import make_task
from .engine import Single
from .reflex import Reflex

def test():
    torch.set_num_threads(1)
    sc,cfg=pair('soft17')
    m=build(sc)
    s=Single(m,sc.dt,True)
    a=make_task(s,sc,replace(cfg,deck_weight=1.15,handover=2.,exchange=2.))
    mode=mj.mjtState.mjSTATE_INTEGRATION
    def state():
        x=np.empty(mj.mj_stateSize(m,mode))
        mj.mj_getState(m,s.d,x,mode)
        return x
    guard=Reflex(s,sc,1.,29.)
    f=guard.command
    for t in (0.,16.,20.,27.,35.,40.,71.):
        a.cfg.start_phase=t*50/a.frames
        a.reset_all(True)
        u=a.refu[int(a.phase.item())].numpy().astype(float)
        inputs=a.observe().clone()
        s.d.ctrl[:]=u
        before=state()
        target=f(round(t*50),s.d.qpos,s.d.qvel,s.d.ctrl)
        np.testing.assert_array_equal(state(),before)
        assert torch.equal(a.observe(),inputs)
        second=f(round(t*50),s.d.qpos,s.d.qvel,u.copy())
        np.testing.assert_array_equal(target,second)
        assert np.isfinite(target).all()
        s.d.ctrl[:]=target
        a1=guard.predict(target)
        q=guard.tmp.qpos.copy()
        mj.mj_step(m,s.d,nstep=11)
        np.testing.assert_array_equal(q,s.d.qpos)
        assert a1[0]<=a1[1] and 0<=a1[3]<=10
    print('Plant unchanged, repeatable actions, identical projected and integrated state.')
if __name__=='__main__':test()
