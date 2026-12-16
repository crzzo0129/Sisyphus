"""Common batched simulator interface. PyTorch tensors alias all state arrays."""
import numpy as np
import torch
import mujoco as mj
from .model import build, Scene

class Engine:
    def __init__(self,cfg,n,device,threads=1):
        self.m=build(cfg)
        self.dec=round(.02/cfg.dt)
        assert abs(self.dec*cfg.dt-.02)<1e-8
        self.n=n
        self.device=torch.device(device)
        self.cuda=self.device.type=='cuda'
        if self.cuda:
            import warp as wp, mujoco_warp as mw
            wp.init()
            wp.set_device(str(self.device) if self.device.index is not None else 'cuda:0')
            self.wp=wp
            self.mw=mw
            # Graph capture cannot use the legacy CUDA null stream.
            self.ts=torch.cuda.Stream(device=self.device)
            self.ts.wait_stream(torch.cuda.current_stream(self.device))
            torch.cuda.set_stream(self.ts)
            self.stream=wp.stream_from_torch(self.ts)
            wp.set_stream(self.stream)
            self.wm=mw.put_model(self.m)
            # Replace per-world GPU printf with the aggregate diagnostic in train.py.
            # Keep all memory/contact/constraint overflow errors enabled.
            self.wm.opt.warn_overflow &= ~(mw.OverflowType.ITERATIONS | mw.OverflowType.LS_ITERATIONS)
            self.d=mw.make_data(self.m,nworld=n,nconmax=34,njmax=168)
            fields=['qpos','qvel','ctrl','qacc_warmstart','geom_xpos','xpos','xquat','qfrc_actuator','time']
            for k in fields:
                setattr(self,k,wp.to_torch(getattr(self.d,k)))
            self.ncon=wp.to_torch(self.d.nacon)
            self.nefc=wp.to_torch(self.d.nefc)
            self.solver_niter=wp.to_torch(self.d.solver_niter)
            # Compile on a valid state before capturing. Training will reset all rows.
            from .model import nominal
            d0=nominal(self.m,cfg)
            self.qpos[:]=torch.as_tensor(d0.qpos,device=device)
            self.ctrl[:]=torch.as_tensor(d0.ctrl,device=device)
            mw.step(self.wm,self.d)
            wp.synchronize()
            with wp.ScopedCapture(stream=self.stream) as capture:
                for _ in range(self.dec):
                    mw.step(self.wm,self.d)
            self.graph=capture.graph
        else:
            from mujoco import batch
            self.d=batch.Batch(self.m,n,nthread=threads,persistent=True)
            for k in ('qpos','qvel','ctrl','qacc_warmstart','geom_xpos','xpos','xmat','qfrc_actuator','time'):
                setattr(self,k,torch.from_numpy(self.d.bind(k)))
            self.xmat=self.xmat.view(n,-1,3,3)

    def step(self):
        if self.cuda: self.wp.capture_launch(self.graph)
        else: self.d.step(nstep=self.dec)

    def check(self):
        if self.cuda:
            nefc=self.nefc.max().item()
            ncon=self.ncon[0].item()
            if nefc>=168 or ncon>=self.n*34:
                raise RuntimeError(f'capacity: contacts={ncon} constraints={nefc}')
        return bool(torch.isfinite(self.qpos).all())

class Single:
    """Use the same tensor-facing code for evaluation in native, unbatched MuJoCo."""
    def __init__(self,m,dt):
        self.m=m
        self.d=mj.MjData(m)
        self.n=1
        self.cuda=False
        self.device=torch.device('cpu')
        for k in ('qpos','qvel','ctrl','qacc_warmstart','geom_xpos','xpos','xmat','qfrc_actuator'):
            setattr(self,k,torch.from_numpy(getattr(self.d,k))[None,...])
        self.time=torch.zeros(1)
        self.xmat=self.xmat.view(1,-1,3,3)
        self.dec=round(.02/dt)
        self.callback=None

    def step(self):
        if self.callback is None: mj.mj_step(self.m,self.d,nstep=self.dec)
        else:
            for _ in range(self.dec):
                self.callback(self.d)
                mj.mj_step(self.m,self.d)
    def check(self):
        return bool(torch.isfinite(self.qpos).all())
