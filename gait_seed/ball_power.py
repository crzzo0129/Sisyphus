"""Audit the energy balance of the free, isotropic sphere in a recorded ramp run.

Reconstruct generalized contact forces from physical contact points and torques.
Integrate each source's work against the midpoint of pre/post-step velocities.
The original simulator states are never reset during the replay. The robot
actuator work is a separate mechanical quantity, not electrical energy.
"""
import argparse,json
import numpy as np
import mujoco as mj
from ramp_review import model_for,OUT,floor_names

def kinetic(v,m,I):
    return .5*(m*(v[:3]@v[:3])+I*(v[3:]@v[3:]))

def ledger(name,save=True):
    m,cfg,surface,meta=model_for(name)
    x=np.load(OUT/(name+'.npz'))
    q,v,u,t=(x[k] for k in ('qpos','qvel','ctrl','t'))
    N=len(q)
    step=m.opt.timestep
    stride=round(meta['step_s']/step)
    d=mj.MjData(m)
    d.qpos[:]=q[0];d.qvel[:]=v[0];d.ctrl[:]=q[0,7:36]
    mj.mj_forward(m,d)
    sphere=m.geom('ball').id
    body=m.geom_bodyid[sphere]
    mass=m.body_mass[body]
    I=m.body_inertia[body,0]
    assert np.allclose(m.body_inertia[body],I,rtol=0,atol=1.e-12)
    assert np.allclose(m.body_ipos[body],0.) and np.allclose(m.dof_damping[-6:],0.)
    floors=set(m.geom(s).id for s in floor_names(surface))
    groups=['left_palm','right_palm','floor','unintended']
    codes={j:0 if m.geom(j).name.startswith('left_pad_') else 1 if m.geom(j).name.startswith('right_pad_')
           else 2 if j in floors else 3 for j in range(m.ngeom)}
    wrenches=np.zeros((N,len(groups),6))
    direct=np.zeros((N,6));tau=np.empty((N,29))
    err=np.empty((N,2))
    cf=np.zeros(6)
    for it in range(N):
        err[it]=np.max(np.abs(d.qpos-q[it])),np.max(np.abs(d.qvel-v[it]))
        if it%stride==0:
            mj.mj_forward(m,d)
            d.ctrl[:]=u[it]
        mj.mj_forward(m,d)
        R=d.xmat[body].reshape(3,3)
        for j,c in enumerate(d.contact):
            if c.geom1==sphere:sign=-1.;other=c.geom2
            elif c.geom2==sphere:sign=1.;other=c.geom1
            else:continue
            mj.mj_contactForce(m,d,j,cf)
            rot=c.frame.reshape(3,3)
            F=sign*(cf[:3]@rot)
            M=sign*(cf[3:]@rot)+np.cross(c.pos-d.qpos[36:39],F)
            bucket=wrenches[it,codes[other]]
            bucket[:3]+=F
            bucket[3:]+=M@R
        direct[it]=d.qfrc_constraint[35:41]
        tau[it]=d.qfrc_actuator[6:35]
        mj.mj_step(m,d)
    consistency=float(np.abs(wrenches.sum(axis=1)-direct).max())
    if consistency>1.e-6:raise ValueError(f'Contact reconstruction residual {consistency}')
    errpos,errvel=err.max(axis=0)
    if max(errpos,errvel)>1.e-7:raise ValueError(f'Replay mismatch {errpos}, {errvel}')
    vfull=np.vstack((v,d.qvel.copy()))
    vhalf=.5*(vfull[1:]+vfull[:-1])
    ball_power=np.einsum('nki,ni->nk',wrenches,vhalf[:,35:41])
    actuator_power=tau*vhalf[:,6:35]
    joint_poswork=np.maximum(actuator_power,0.).sum(axis=0)*step
    joint_negwork=np.minimum(actuator_power,0.).sum(axis=0)*step
    ballwork=ball_power.sum(axis=0)*step
    grav=-mass*m.opt.gravity@(d.qpos[36:39]-q[0,36:39])
    kin=kinetic(vfull[-1,35:41],mass,I)-kinetic(vfull[0,35:41],mass,I)
    # MuJoCo uses x[k+1]=x[k]+dt*v[k+1]. This known difference from the
    # midpoint velocity telescopes for the constant gravity used here.
    end_bias=-.5*step*mass*m.opt.gravity@(vfull[-1,35:38]-vfull[0,35:38])
    imbalance=grav+kin-ballwork.sum()
    ratings=m.jnt_actfrcrange[1:30]
    torque_ratio=np.maximum(tau/ratings[:,1],tau/ratings[:,0])
    ir,jr=np.unravel_index(torque_ratio.argmax(),torque_ratio.shape)
    record=dict(name=name,frames=N,replay_max_qpos_error=float(errpos),replay_max_qvel_error=float(errvel),
        sphere_mass_kg=float(mass),inertia_kg_m2=float(I),wrench_reconstruction_max_abs=float(consistency),
        source_work_J={key:float(w) for key,w in zip(groups,ballwork)},
        work_into_ball_from_palms_J=float(ballwork[0]+ballwork[1]),
        change_potential_ball_J=float(grav),change_kinetic_ball_J=float(kin),
        raw_balance_residual_J=float(imbalance),integration_gravity_correction_J=float(end_bias),
        corrected_residual_J=float(imbalance-end_bias),
        peak_abs_extra_sphere_wrench=float(np.abs(wrenches[:,3]).max()),
        joint_positive_work_J=float(joint_poswork.sum()),joint_negative_work_J=float(joint_negwork.sum()),
        joint_net_work_J=float((joint_poswork+joint_negwork).sum()),
        maximum_actuator_torque_fraction=float(torque_ratio[ir,jr]),
        peak_torque_fraction_joint=m.joint(jr+1).name,peak_torque_fraction_time_s=float(t[ir]),
        saturated_actuator_frames=int(np.sum((torque_ratio>=1.-1.e-8).any(axis=1))),
        details='Midpoint discrete sphere work including contact-point force and free couple. Robot actuator work uses applied generalized actuator forces. Electrical losses and battery consumption are outside this model.')
    if abs(imbalance-end_bias)>1.e-5:raise ValueError(record)
    print(json.dumps(record,indent=2))
    if save:
        (OUT/(name+'_energy.json')).write_text(json.dumps(record,indent=2),encoding='utf8')
        np.savez_compressed(OUT/(name+'_energy.npz'),t=t,wrenches=wrenches,groups=np.array(groups),
                            sphere_power=ball_power,actuator_power=actuator_power,actuator_tau=tau)
    return record

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    ledger(p.parse_args().name)
