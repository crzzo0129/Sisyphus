"""Measure rolling kinematics and mechanical work in completed audited episodes."""
from scene import *
from certify import digest
import argparse

DEFAULT=('episode_mixed_phase','episode_heavier_phase','episode_incline_phase')

def rigid_energy(m,d,q,v):
    d.qpos[:]=q;d.qvel[:]=v
    mj.mj_forward(m,d)
    mj.mj_energyPos(m,d)
    mj.mj_energyVel(m,d)
    body=m.body('pelvis').id;ball_body=m.geom_bodyid[m.geom('ball').id]
    gravity=m.opt.gravity
    ball=-m.body_mass[ball_body]*np.dot(gravity,d.xipos[ball_body])
    robot=-m.body_subtreemass[body]*np.dot(gravity,d.subtree_com[body])
    return np.array([ball,robot,d.energy[0]-ball-robot,d.energy[1]])

def measure(name):
    ref=json.loads((OUT/(name+'_verified.json')).read_text(encoding='utf8'))
    if ref.get('failures') or ref['external'] or ref['steps']!=34750 or not ref['geometry']:
        raise ValueError('Use a complete, accepted dense replay')
    with np.load(OUT/(name+'.npz'),allow_pickle=False) as z:
        task=Task(**json.loads(str(z['task'])))
        q=z['qpos'];v=z['qvel'];tau=z['tau'];t=z['t'];commands=z['ctrl']
        for key,array in (('qpos',q),('qvel',v),('t',t),('ctrl',commands)):
            if digest(array)!=ref['sha256'][key]:raise ValueError('Replay digest mismatch')
    m,d,_=make_turn(task,True)
    radius=float(m.geom('ball').size[0])
    dt=task.dt
    if dt!=.002 or not np.allclose(np.diff(t),dt):raise ValueError('Unexpected time grid')
    d.qpos[:]=q[0];d.qvel[:]=v[0]
    measured=np.empty_like(tau)
    for i,command in enumerate(commands):
        d.ctrl[:]=command
        mj.mj_step(m,d)
        measured[i]=d.qfrc_actuator[6:35]
    tau_error=float(np.max(abs(measured-tau)))
    if tau_error>1e-8 or np.max(abs(d.qpos-q[-1]))>1e-9:raise ValueError('Replay mismatch')
    omega=Rotation.from_quat(q[:,[40,41,42,39]]).apply(v[:,38:41])
    roll=radius*np.column_stack((omega[:,1],-omega[:,0]))
    tangent=v[:,35:37]-roll
    speed=np.linalg.norm(tangent,axis=1)
    # The simulator logs generalized motor torques for each discrete step.
    # Check the work convention against trapezoidal joint-velocity integration.
    actual=tau*np.diff(q[:,7:36],axis=0)
    trap=tau*(v[1:,6:35]+v[:-1,6:35])*(dt*.5)
    labels=['opening','support_transfer','rear_alignment','backward_walk']
    bounds=[round(ti/dt) for ti in (0.,10.76,43.62,47.96,69.50)]
    energy={i:rigid_energy(m,d,q[i],v[i]) for i in bounds}
    def summary(i,j):
        mov=(q[j,36:38]-q[i,36:38])*1000.
        integrated=np.sum(roll[i+1:j+1],axis=0)*dt*1000.
        track=np.linalg.norm(np.diff(q[i:j+1,36:38],axis=0),axis=1).sum()*1000.
        slip=(speed[i:j]+speed[i+1:j+1]).sum()*dt*500.
        W=actual[i:j]
        changes=energy[j]-energy[i]
        groups=np.maximum(W,0.).sum(axis=0)
        return dict(begin_s=t[i],end_s=t[j],ball_translation_mm=mov,
           ball_path_mm=track,integrated_rolling_mm=integrated,net_discrepancy_mm=mov-integrated,
           integrated_slip_mm=slip,slip_speed_mm_s=np.quantile(speed[i:j+1],[.5,.95,1.])*1e3,
           positive_motor_work_J=np.maximum(W,0.).sum(),negative_motor_work_J=np.minimum(W,0.).sum(),
           net_motor_work_J=W.sum(),midpoint_net_motor_work_J=trap[i:j].sum(),
           positive_work_by_group_J=dict(legs=groups[:12].sum(),waist=groups[12:15].sum(),arms=groups[15:].sum()),
           sphere_gravity_J=changes[0],robot_gravity_J=changes[1],elastic_J=changes[2],kinetic_J=changes[3],
           mechanical_increase_J=changes.sum(),net_minus_mechanical_increase_J=W.sum()-changes.sum())
    out=dict(case=name,slope_deg=task.slope,mass_kg=task.mass,radius_m=radius,dt=dt,
        qpos_sha256=ref['sha256']['qpos'],tau_sha256=digest(tau),replay_max_tau_error_Nm=tau_error,
        total=summary(0,len(t)-1),
        intervals={k:summary(i,j) for k,i,j in zip(labels,bounds[:-1],bounds[1:])})
    a=out['total']
    for key in ('ball_path_mm','integrated_slip_mm','net_motor_work_J','mechanical_increase_J'):
        if not np.isclose(sum(r[key] for r in out['intervals'].values()),a[key]):
            raise ValueError('Phase sum mismatch')
    print(name,'dx/rotation/slip mm',np.round([a['ball_translation_mm'][0],
        a['integrated_rolling_mm'][0],a['integrated_slip_mm']],3),'J motor/midpoint/sphere/robot',
        np.round([a['net_motor_work_J'],a['midpoint_net_motor_work_J'],a['sphere_gravity_J'],a['robot_gravity_J']],2),flush=True)
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases',nargs='*',default=DEFAULT)
    args=parser.parse_args()
    dump(OUT/'phase_mechanics.json',[measure(name) for name in args.cases])
