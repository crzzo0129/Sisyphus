"""CPU / GPU diagnostic comparison before policy training."""
from .engine import Engine,Single
from .model import Scene,build,nominal
from .task import Task,Push
import numpy as np
import torch

def test(n=64,shape="sphere"):
    torch.set_num_threads(1)
    sc=Scene(pad_shape=shape,iterations=10,compliance=.018,sole_tau=.012,ball_tau=.016)
    cpu=Single(build(sc),sc.dt,True)
    gpu=Engine(sc,n,'cuda',pressure=True)
    cfg=Task(load_weight=1.4,slip_weight=3.,contact_slip=7.,pacing=1.)
    a,b=Push(cpu,sc,cfg),Push(gpu,sc,cfg)
    for phase in (0.,.20,.42,.5):
        cfg.start_phase=phase
        a.reset_all(True)
        b.reset_all(True)
        d0=nominal(cpu.m,sc,gap=-.0016)
        if phase==0:
            for eng in (cpu,gpu):
                eng.qpos[:]=torch.tensor(d0.qpos,device=eng.device)
                eng.qvel[:]=0.
        r1=a.step(torch.zeros(1,29),False)[0]
        r2=b.step(torch.zeros(n,29,device='cuda'),False)[0]
        p1=cpu.gauge.force.numpy()
        p2=gpu.gauge.force.cpu().numpy()
        print('TEST',phase,float(p1.sum()),float(p2[0].sum()),
              np.abs(p2-p1).max(),float((r2.cpu()-r1).abs().max()),np.max(abs(gpu.qpos.cpu().numpy()-cpu.qpos.numpy())))
        assert np.max(abs(gpu.qpos.cpu().numpy()-cpu.qpos.numpy()))<.0008
        assert np.max(abs(p2-p1))<.4
        assert float((r2.cpu()-r1).abs().max())<.02
if __name__=="__main__":test()
