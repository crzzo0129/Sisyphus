"""Common batched simulator interface. PyTorch tensors alias all state arrays."""
import numpy as np
import torch
import mujoco as mj
from .model import build, Scene

class Engine:
    def __init__(self,cfg,n,device,threads=1,pressure=False,domain=None):
        self.gauge=None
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
            if cfg.pivot:
                # GPU training only. The native pivot plant retains 55 Newton
                # iterations and the original shoulder collision hulls.
                self.m.opt.iterations=cfg.iterations
            self.wm=mw.put_model(self.m)
            if domain is not None:
                from .ensemble import assign
                assign(self,domain)
            # Replace per-world GPU printf with the aggregate diagnostic in train.py.
            # Keep all memory/contact/constraint overflow errors enabled.
            self.wm.opt.warn_overflow &= ~(mw.OverflowType.ITERATIONS | mw.OverflowType.LS_ITERATIONS)
            # An 18-plane incline produces many broad-phase candidates even
            # with only one load-bearing plane. Allocate for both passes.
            self.contacts,self.constraints=(128,256) if cfg.course or cfg.pivot else (48,192)
            self.d=mw.make_data(self.m,nworld=n,nconmax=self.contacts,njmax=self.constraints)
            fields=['qpos','qvel','ctrl','qacc_warmstart','geom_xpos','xpos','xquat','qfrc_actuator','time']
            for k in fields:
                setattr(self,k,wp.to_torch(getattr(self.d,k)))
            self.ncon=wp.to_torch(self.d.nacon)
            self.nefc=wp.to_torch(self.d.nefc)
            self.ncandidates=wp.to_torch(self.d.ncollision)
            self.flags=wp.to_torch(self.d.overflow)
            self.faults=torch.zeros_like(self.flags)
            self.fatal=int(mw.OverflowType.ALL & ~(mw.OverflowType.ITERATIONS|mw.OverflowType.LS_ITERATIONS))
            self.solver_niter=wp.to_torch(self.d.solver_niter)
            # Compile on a valid state before capturing. Training will reset all rows.
            from .model import nominal
            d0=nominal(self.m,cfg)
            self.qpos[:]=torch.as_tensor(d0.qpos,device=device)
            self.ctrl[:]=torch.as_tensor(d0.ctrl,device=device)
            mw.step(self.wm,self.d)
            if pressure:
                from .pressure import init_gpu_gauge
                self.gauge=init_gpu_gauge(self)
                self.gauge.sense(0)
            wp.synchronize()
            with wp.ScopedCapture(stream=self.stream) as capture:
                if self.gauge: self.gauge.out.zero_()
                for k in range(self.dec):
                    mw.step(self.wm,self.d)
                    self.faults.bitwise_or_(self.flags)
                    if self.gauge: self.gauge.sense(k)
            self.graph=capture.graph
        else:
            if domain is not None: raise ValueError('Use one CPU Batch per configuration')
            if pressure: raise ValueError('Batch contact gauge needs Warp. Single CPU replay is supported.')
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
            candidates=self.ncandidates[0].item()
            fault=int((self.faults & self.fatal).max().item())
            if fault or candidates>=self.n*self.contacts:
                raise RuntimeError(f'contact or dynamics fault: {fault}, candidates={candidates}, capacity={self.n*self.contacts}')
            if nefc>=self.constraints or ncon>=self.n*self.contacts:
                raise RuntimeError(f'capacity: contacts={ncon} constraints={nefc}')
        return bool(torch.isfinite(self.qpos).all())

class Single:
    """Use the same tensor-facing code for evaluation in native, unbatched MuJoCo."""
    def __init__(self,m,dt,pressure=False):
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
        self.target_filter=None
        from .pressure import CpuGauge
        self.gauge=CpuGauge(m,self.dec) if pressure else None

    def step(self):
        if self.target_filter is not None:
            self.d.ctrl[:]=self.target_filter(round(self.d.time/.02),self.d.qpos,self.d.qvel,self.d.ctrl)
        if self.callback is None and not self.gauge: mj.mj_step(self.m,self.d,nstep=self.dec)
        else:
            if self.gauge: self.gauge.out.fill(0.)
            for k in range(self.dec):
                if self.callback: self.callback(self.d)
                mj.mj_step(self.m,self.d)
                if self.gauge: self.gauge.sense(self.m,self.d,k)
    def check(self):
        return bool(torch.isfinite(self.qpos).all())
