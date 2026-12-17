"""Per-contact mechanical work using MuJoCo constraint rows, in joules.

The force-conjugate generalized rates J*v are evaluated at the beginning
of each step and again at the mean of the two endpoint rates. For elliptic
cones, the corresponding rows in efc_force are the local contact wrench.
Check every component with mj_contactForce and independently compare the
total power against qfrc_constraint*v. Preserve integration residuals.
"""
from relay_verify import open_case, OUT, mj, np
from relay_full import get
import hashlib,json,argparse

def work(tag,lo,hi):
    m,s,sc,cfg,x=open_case(tag)
    check=get(tag,'_validated')
    assert check['passed'] and check['hashes']['qpos']==cfg['qhash']
    q=x['qpos'];v=x['qvel'];u=x['ctrl'];t=x['t'];dt=sc.dt
    assert hashlib.sha256(q.tobytes()).hexdigest()==cfg['qhash']
    assert hashlib.sha256(u.tobytes()).hexdigest()==check['hashes']['ctrl']
    assert m.opt.cone==mj.mjtCone.mjCONE_ELLIPTIC
    a,b=round(lo/dt),round(hi/dt)
    assert 0<=a<b<len(t) and abs(t[a]-lo)<1.e-8 and abs(t[b]-hi)<1.e-8
    pads={m.geom(f'{side}_pad_{i}').id for side in ('left','right') for i in range(9)}
    floor={m.geom(k).id for k in s.faces}
    feet={m.geom(k+'_foot').id for k in ('left','right')}
    ball=m.geom('ball').id;chest=m.geom('chest_pad').id
    names=('foot_ground','palm_sphere','chest_sphere','sphere_ground')
    labels=('normal','sliding','spinning','rolling')
    d=mj.MjData(m)
    d.qpos[:]=q[0];d.qvel[:]=v[0];d.ctrl[:]=q[0,7:36];mj.mj_forward(m,d)
    wrench=np.zeros(6);net=np.zeros((2,len(names),6));checks=np.zeros(4)
    # Actuator, internal passive, dry friction, other constraints,
    # full constraint, bias, actual momentum change at fixed mass matrix.
    generalized=np.zeros((2,7))
    dry=int(mj.mjtConstraint.mjCNSTR_FRICTION_DOF)
    contact=int(mj.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC)
    def energy():
        mv=np.empty(m.nv);mj.mj_mulM(m,d,mv,d.qvel)
        pot=-m.body_mass*(d.xipos@m.opt.gravity)
        return np.array([.5*d.qvel@mv,pot.sum(),pot[m.body('boulder').id]])
    for i in range(b+1):
        assert np.array_equal(q[i],d.qpos) and np.array_equal(v[i],d.qvel)
        mj.mj_forward(m,d);d.ctrl[:]=u[i];mj.mj_forward(m,d)
        if i==a:e0=energy()
        if i==b:e1=energy();break
        if i>=a:
            types=d.efc_type;force=d.efc_force
            rates=np.array([v[i],.5*(v[i]+v[i+1])])
            velocity=np.zeros((2,d.nefc))
            for k in range(2):mj.mj_mulJacVec(m,d,velocity[k],rates[k])
            actual=np.empty(m.nv);mj.mj_mulM(m,d,actual,(v[i+1]-v[i])/dt)
            generalized[:,0]+=rates@d.qfrc_actuator*dt
            generalized[:,1]+=rates@d.qfrc_passive*dt
            generalized[:,2]+=velocity[:,types==dry]@force[types==dry]*dt
            extra=(types!=dry)&(types!=contact)
            generalized[:,3]+=velocity[:,extra]@force[extra]*dt
            generalized[:,4]+=rates@d.qfrc_constraint*dt
            generalized[:,5]+=rates@d.qfrc_bias*dt
            generalized[:,6]+=rates@actual*dt
            checks[0]=max(checks[0],abs(velocity@force-rates@d.qfrc_constraint).max())
            checks[1]=max(checks[1],abs(velocity[0]-d.efc_vel).max(initial=0.))
            size=0
            for j,c in enumerate(d.contact):
                if c.efc_address<0:continue
                pair={c.geom1,c.geom2}
                if pair&feet and pair&floor:part=0
                elif ball in pair and pair&pads:part=1
                elif ball in pair and chest in pair:part=2
                elif ball in pair and pair&floor:part=3
                else:raise RuntimeError('unexpected contact')
                ix=slice(c.efc_address,c.efc_address+c.dim)
                assert np.all(types[ix]==contact)
                size+=c.dim
                mj.mj_contactForce(m,d,j,wrench)
                checks[2]=max(checks[2],abs(wrench[:c.dim]-force[ix]).max(initial=0.))
                net[:,part,:c.dim]+=velocity[:,ix]*force[ix]*dt
            assert size==np.sum(types==contact)
        mj.mj_step(m,d)
    de=e1-e0;total=de[0]+de[1]
    checks[3]=abs(net.sum(axis=(1,2))+generalized[:,2:4].sum(axis=1)-generalized[:,4]).max()
    assert max(checks)<1.e-7
    def summary(k):
        z=net[k];terms=np.stack([z[:,0],z[:,1:3].sum(axis=1),z[:,3],z[:,4:6].sum(axis=1)],axis=1)
        contacts={n:dict(**dict(zip(labels,row.tolist())),sum=float(row.sum())) for n,row in zip(names,terms)}
        act,passive,friction,extra,cons,bias,acc=map(float,generalized[k])
        residual=float(total-act-passive-cons)
        implicit=acc-(act+passive+cons-bias)
        return dict(contacts_J=contacts,actuator_J=act,passive_J=passive,dry_joint_J=friction,
            other_constraint_J=extra,total_constraint_J=cons,unaccounted_J=residual,
            discrete_dynamics_correction_J=implicit,energy_quadrature_remainder_J=residual-implicit)
    return dict(name=tag,qhash=cfg['qhash'],interval_s=[lo,hi],frames=b-a,
        kinetic_change_J=float(de[0]),potential_change_J=float(de[1]),
        potential_sphere_J=float(de[2]),potential_robot_J=float(de[1]-de[2]),
        max_power_reconstruction_error_W=float(checks[0]),max_constraint_velocity_error=float(checks[1]),
        max_wrench_component_error=float(checks[2]),max_constraint_work_error_J=float(checks[3]),
        midpoint=summary(1),left=summary(0))

def run(tag,pair):
    path=OUT/(tag+'.json')
    if path.exists():raise FileExistsError(path)
    z=get(pair)
    assert z['cycles']==7 and all(z['same_history'].values())
    rows={}
    for name in ('relay','control'):
        r=z[name]
        result=work(r['trace'],r['start_s'],r['stop_exclusive_s'])
        assert result['qhash']==r['qhash']
        rows[name]=result
        v=result['midpoint']
        print(name,'actuator %.3f J, gravity %.3f J, residual %.3f J'%(
            v['actuator_J'],result['potential_change_J'],v['unaccounted_J']),flush=True)
    data=dict(pair=pair,rows=rows,notes=[
        'Work on the entire mechanical system. Negative contact work is dissipation. A positive term can include recovery of elastic indentation or numerical error.',
        'Normal and sliding are translational, spinning about the contact normal and rolling about its tangents are rotational.',
        'Left uses rates at the start of the step. Midpoint uses average generalized endpoint rates at the current contact Jacobian and force.',
        'Residual equals change in kinetic plus gravitational energy minus actuator, passive and constraint work. It includes integrator and force quadrature errors.',
        'Motor net work at these sample rates and signed per-joint work from measured joint travel use different quadratures. Neither measures battery consumption.'])
    path.write_text(json.dumps(data,indent=2),encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('pair')
    run(**vars(p.parse_args()))
