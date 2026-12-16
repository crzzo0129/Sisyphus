"""Identity of the policy plant with the turning study and contact sensors."""
from .motion import read
from .model import Scene,build
from .pressure import CpuGauge
from .screen import Meter
from dataclasses import replace
from pathlib import Path
import argparse,hashlib
import mujoco as mj
import numpy as np

def setup(name):
    ref=read(name)
    plant=ref['meta']['plant']
    cfg=Scene(dt=.002,head=False,vest=True,pivot=plant,slope=plant['slope'],mass=plant['mass'],
              hand_mu=plant['hand_mu'],body_mu=plant['mu'],pad_shape='tile',iterations=10)
    return cfg,ref

def check(name,source=None):
    from brace.pivot.scene import Task,make_turn
    from .ensemble import clone_fields
    cfg,ref=setup(name)
    m=build(cfg)
    m0,_,_=make_turn(Task(**cfg.pivot))
    for k in ('body_mass','body_parentid','body_inertia','jnt_range','jnt_actfrcrange','geom_bodyid','geom_type',
              'geom_size','geom_quat','geom_pos','geom_friction','pair_geom1','pair_geom2','pair_dim','pair_friction',
              'actuator_biasprm','actuator_gainprm','actuator_ctrlrange','dof_damping','dof_armature','dof_frictionloss'):
        np.testing.assert_array_equal(getattr(m,k),getattr(m0,k))
    d=mj.MjData(m)
    gauge=CpuGauge(m,10);meter=Meter(m,10)
    original=np.load(source) if source else None
    x=np.array(ref['q'])
    y=np.array(ref['v'])
    u=np.array(ref['u'])
    if original is not None:
        for k in ('qpos','qvel','ctrl'):
            assert hashlib.sha256(original[k].tobytes()).hexdigest()==ref['meta']['source'][k]
        np.testing.assert_array_equal(u.repeat(10,0),original['ctrl'])
    d.qpos[:]=x[0]
    d.qvel[:]=y[0]
    forces=np.empty((10,31))
    peak=np.zeros(3)
    for i,cmd in enumerate(u):
        a=np.max(abs(d.qpos-x[i]));b=np.max(abs(d.qvel-y[i]))
        if a>1.e-8 or b>1.e-7:raise ValueError(('Trajectory difference',i,a,b))
        d.ctrl[:]=cmd
        for k in range(10):
            mj.mj_step(m,d)
            gauge.sense(m,d,k)
            meter.observe(d,k,forces[k])
        avg=forces.mean(0)
        curve=np.r_[avg[:9].sum(),avg[9:18].sum(),avg[18:21].sum(),avg[22:24],avg[[19,20,18]]]
        err=np.max(abs(curve-np.array(ref['loads'][i])))
        peak=np.maximum(peak,[a,b,err])
        if i%31==0:
            np.testing.assert_allclose(gauge.out,meter.out,rtol=1.e-5,atol=1.e-4)
            assert not forces[:,[21,28,29]].max()
        gauge.out.fill(0.)
    assert peak[-1]<1.e-5,peak
    if original is not None:np.testing.assert_array_equal(d.qpos,original['qpos'][-1])
    print(name,len(u)*10,'steps, max native q/v/load error',peak)
    angles=np.array([12.,11.93,12.04])
    masses=np.array([30.,30.2,29.83])
    rolling=np.array([.015,.0153,.0147])
    tables=clone_fields(m,angles,masses,rolling)
    for row,(ang,ms,rr) in enumerate(zip(angles,masses,rolling)):
        n=build(replace(cfg,slope=ang,mass=ms,rolling=rr))
        for key,table in tables.items():
            arr=n.opt.gravity if key=='gravity' else getattr(n,key)
            np.testing.assert_allclose(table[row],arr,atol=5e-7,rtol=1.e-6)
    print('domain checks',list(tables))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--source',type=Path)
    a=p.parse_args()
    check(a.name,a.source)
