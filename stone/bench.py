"""GPU/CPU contact parity and throughputs in physical and 50 Hz control steps."""
import os
from time import perf_counter
import json
import numpy as np
import mujoco as mj
import warp as wp
import mujoco_warp as mw
from .model import Scene, build, nominal

def run(n=1024,dt=.004,pads=9,iterations=6,rad=.72):
    cfg=Scene(dt=dt,pads=pads,iterations=iterations,radius=rad)
    m=build(cfg)
    d=nominal(m,cfg,gap=-.0005)
    dec=round(.02/dt)
    wp.init()
    wp.set_device('cuda:0')
    print('BENCH',n,dt,pads,iterations,wp.__version__,mj.__version__,flush=True)
    t=perf_counter()
    wm=mw.put_model(m)
    wm.opt.warn_overflow &= ~(mw.OverflowType.ITERATIONS | mw.OverflowType.LS_ITERATIONS)
    wd=mw.put_data(m,d,nworld=n,nconmax=32,njmax=156)
    q0=wp.clone(wd.qpos)
    v0=wp.clone(wd.qvel)
    def reset():
        wp.copy(wd.qpos,q0)
        wp.copy(wd.qvel,v0)
        wd.qacc_warmstart.zero_()
    mw.step(wm,wd)
    wp.synchronize()
    print('COMPILED',round(perf_counter()-t,2),flush=True)
    reset()
    mj.mj_step(m,d)
    mw.step(wm,wd)
    err1=np.abs(d.qvel-wd.qvel.numpy()[0])
    ncon=int(wd.nacon.numpy()[0]) if hasattr(wd,'nacon') else None
    print('ONE',ncon,'CPU',d.ncon,'max|dv|',err1.max(),flush=True)
    with wp.ScopedCapture() as capture:
        for _ in range(dec):
            mw.step(wm,wd)
    for _ in range(4):
        wp.capture_launch(capture.graph)
        mj.mj_step(m,d,nstep=dec)
    wp.synchronize()
    err2=abs(wd.qpos.numpy()[0]-d.qpos)
    print("ROLL",d.qpos[:3],wd.qpos.numpy()[0,:3],err2.max(),flush=True)
    N=250
    t=perf_counter()
    for i in range(N):
        if i%10==0: reset()
        wp.capture_launch(capture.graph)
    wp.synchronize()
    elapsed=perf_counter()-t
    q=wd.qpos.numpy()
    results=dict(nworld=n,dt=dt,pads=pads,iters=iterations,ctrl_s=n*N/elapsed,
                substeps_s=n*N*dec/elapsed,finite=bool(np.isfinite(q).all()),
                spread=float(np.ptp(q,axis=0).max()),max_delta_v=float(err1.max()),
                max_delta_q=float(err2.max()),t=elapsed)
    print('RESULT',json.dumps(results),flush=True)
    return results

if __name__=='__main__':
    import sys
    i=int(sys.argv[1]) if len(sys.argv)>1 else 0
    grid=[(1024,.004,9,6),(2048,.004,9,6),(4096,.004,9,6),(2048,.002,9,6),
          (1024,.004,5,6),(2048,.004,5,6),(4096,.004,5,6),(2048,.004,9,4)]
    run(*grid[i%8])
