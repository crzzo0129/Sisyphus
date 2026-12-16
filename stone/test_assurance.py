"""Reward and sensor ablations must not change the unforced dynamics."""
from dataclasses import replace
import numpy as np
import torch
from .engine import Single
from .task import make_task
from .model import build
from .test_course import pair
from .train import Net
from .sequence import zero_tactile

def test():
    torch.set_num_threads(1)
    torch.manual_seed(5338)
    cfg,task=pair('ramp16')
    a=make_task(Single(build(cfg),cfg.dt,True),cfg,replace(task,inputs='inertial'))
    b=make_task(Single(build(cfg),cfg.dt,True),cfg,replace(task,inputs='tactile',assurance=1.4))
    p=Net(208,64)
    copy=Net(208,64)
    copy.load_state_dict(p.state_dict())
    zero_tactile(copy.actor)
    zero_tactile(copy.critic)
    with torch.no_grad():
        for phase in [0.,.3,.55,.8,.99]:
            a.cfg.start_phase=b.cfg.start_phase=phase
            a.reset_all(True)
            b.reset_all(True)
            for i in range(8):
                obs=a.observe()
                touch=b.observe()
                for v,w in zip(p(obs),copy(touch)):
                    torch.testing.assert_close(v,w,atol=1e-6,rtol=1e-6)
                raw=torch.randn(1,29)*.016
                a.step(raw,False)
                trace=[]
                def after(d):
                    if d.time>0:
                        trace.append(d.qfrc_actuator[6:35].copy())
                b.eng.callback=after
                reward=b.step(raw,False)[0]
                assert torch.isfinite(reward).all()
                tau=torch.as_tensor(trace[-9],dtype=torch.float32).abs()/b.limits
                torch.testing.assert_close(tau,b.request[0].clamp(max=1.),rtol=1.e-4,atol=5.e-5)
                assert torch.equal(a.eng.qpos,b.eng.qpos)
    print('New channels preserve both inherited networks at initialization.')
    print('40 leading-edge PD effort predictions match actual clipped torque.')
if __name__=='__main__':test()
