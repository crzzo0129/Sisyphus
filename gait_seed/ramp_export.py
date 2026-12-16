"""Export recorded states and actions by control interval for PPO reference use.

This is a downsampled target dataset. A 50 Hz command mean does not replace
the high-rate stabilizing controller. Original substeps remain available.
"""
import argparse,json
from pathlib import Path
import numpy as np
import mujoco as mj
from ramp_review import model_for,OUT
from walk import clock
from terrain import qy

def export(name,frequency=50):
    m,cfg,surface,meta=model_for(name)
    s=dict(np.load(OUT/f'{name}.npz'))
    report=dict(np.load(OUT/f'{name}_replay.npz'))
    stride=round(1./(frequency*cfg.dt))
    if stride<1 or abs(cfg.dt*stride*frequency-1.)>1.e-8:
        raise ValueError('The reference interval must be a whole number of physics steps.')
    n=len(s['t'])//stride
    end=n*stride;take=slice(0,end,stride)
    def batch(arr):
        return arr[:end].reshape((n,stride)+arr.shape[1:])
    def mean(arr):
        return batch(arr).mean(axis=1)
    q=s['qpos'][take].copy();v=s['qvel'][take].copy();t=s['t'][take]
    qlocal=q.copy();vlocal=v.copy()
    origin=np.zeros((n,3));basis=np.zeros((n,3,3))
    g=meta['gait'];period=2.*g['step_t']
    gd=g['stop_cycle']*period
    u=np.array([clock(x-g['start'],g['ramp'])-clock(x-g['start']-gd,g['ramp']) for x in t])
    phase=(u/period)%1.
    phase[np.isclose(phase,1.,atol=1.e-10)]=0.
    grade=np.zeros(n)
    for i in range(n):
        p=surface.project(q[i,:3])
        origin[i],basis[i]=surface.frame(p)
        angle=surface.angle(p)
        grade[i]=np.rad2deg(angle)+cfg.slope
        for j,k in ((0,0),(36,35)):
            qlocal[i,j:j+3]=basis[i].T@(q[i,j:j+3]-origin[i])
            mj.mju_mulQuat(qlocal[i,j+3:j+7],qy(angle),q[i,j+3:j+7])
            vlocal[i,k:k+3]=basis[i].T@v[i,k:k+3]
    frame_err=np.max(np.abs(origin+np.einsum('nij,nj->ni',basis,qlocal[:,36:39])-q[:,36:39]))
    if frame_err>1.e-11:raise AssertionError(frame_err)
    data=dict(t=t,phase=phase,progress=report['center_arc'][take],phase_sin_cos=np.column_stack([
                  np.sin(phase*2*np.pi),np.cos(phase*2*np.pi)]),
              qpos=q,qvel=v,qpos_local=qlocal,qvel_local=vlocal,frame_origin=origin,frame_basis=basis,
              gravity_local=np.einsum('nji,j->ni',basis,m.opt.gravity),
              grade_under_pelvis_deg=grade,grade_under_ball_deg=report['grade'][take],
              ctrl_first=s['ctrl'][take],ctrl_mean=mean(s['ctrl']),ctrl_substeps=batch(s['ctrl']),
              pressure_N=mean(s['pad_N']),F_world=mean(s['F']),M_world=mean(s['M']),
              F_local=np.einsum('nji,nkj->nki',basis,mean(s['F'])),
              foot_reference_share=mean(s['w_foot']),hand_reference_share=mean(s['w_hand']),
              ground_N=mean(report['contact_N'].sum(axis=-1)))
    info=dict(source=name,physics_hz=1./cfg.dt,reference_hz=frequency,stride=stride,
              intervals=n,excluded_terminal_steps=len(s['t'])-end,period_s=period,
              units='m, s, N, Nm, rad unless a field ends with _deg',
              qpos='root xyz+wxyz; 29 hinge angles; stone xyz+wxyz',
              qvel='root xyz velocity and local angular rates; 29 hinge rates; stone xyz velocity and local angular rates',
              frame='Stationary local inertial basis at each pelvis projection. p_world=frame_origin+frame_basis@p_local; linear velocities are expressed, not differentiated, in this frame.',
              force='Reaction forces ON left sole, right sole, left palm, right palm. World refers to the lower-plane frame.',
              normal='pressure_N gives normal loads per hand patch in newtons; ground_N is left foot, right foot, stone.',
              phase='0 is two-foot support entering left stance, 0.5 enters right. Stopped phases held at zero.',
              state='First physical state of the interval. Mean forces and targets use the following full set of physical substeps.',
              control='Position targets in radians. Do not replay means as a stabilizing policy. ctrl_substeps preserves the recorded inputs.',
              joint_names=[m.joint(i+1).name for i in range(29)],
              actuator_names=[m.actuator(i).name for i in range(29)],kp=m.actuator_gainprm[:,0].tolist(),
              cmd_limits=m.actuator_ctrlrange.tolist(),initial_gravity=m.opt.gravity.tolist(),
              frame_roundtrip_max_error_m=float(frame_err),qhash=meta['qhash'])
    out=OUT/f'{name}_reference_{frequency}hz'
    np.savez_compressed(str(out)+'.npz',**data,meta=json.dumps(info))
    Path(str(out)+'.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    print(out.name,n,stride,frame_err)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('--hz',type=int,default=50)
    a=p.parse_args();export(a.name,a.hz)
