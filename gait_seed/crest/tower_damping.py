"""Resolve passive work into joint damping and check frequency content."""
from relay_verify import open_case, OUT, np
from relay_full import get
import argparse,hashlib,json

groups={'shoulder':[15,16,17,22,23,24], 'elbow':[18,25], 'wrist':[19,20,21,26,27,28],
        'arms':list(range(15,29)), 'trunk':[12,13,14], 'legs':list(range(12)), 'all':list(range(29))}
def analyze(case,pair,cost):
    r=pair[case];check=cost['rows'][case]
    m,s,sc,cfg,x=open_case(r['trace'])
    assert cfg['qhash']==r['qhash']==check['qhash']==hashlib.sha256(x['qpos'].tobytes()).hexdigest()
    proof=get(r['trace'],'_validated')
    assert proof['passed'] and proof['hashes']['qvel']==hashlib.sha256(x['qvel'].tobytes()).hexdigest()
    dt=sc.dt;lo,hi=check['interval_s'];i,j=round(lo/dt),round(hi/dt)
    assert j-i==2660==r['frames']==check['frames']
    v=x['qvel'][i:j+1,6:35];mid=.5*(v[1:]+v[:-1])
    z=m.dof_damping[6:35]
    assert not np.any(m.dof_damping[:6]) and not np.any(m.dof_damping[35:])
    # Passive force is evaluated at v[n]. Project that original force onto
    # the same endpoint-average velocity used by the mechanical work audit.
    damping=dt*(v[:-1]*mid).sum(axis=0)*z
    assert abs(damping.sum()+check['midpoint']['passive_J'])<1.e-6
    f=np.fft.rfftfreq(len(mid),dt)
    spectrum=np.abs(np.fft.rfft(mid,axis=0))**2
    spectrum[1:-1]*=2.
    spectrum/=len(mid)
    assert np.max(np.abs(spectrum.sum(axis=0)-(mid*mid).sum(axis=0)))<1.e-7
    effort=dt*spectrum*z[None,:]
    def row(ids):
        e=effort[:,ids].sum(axis=1);u=mid[:,ids]
        return dict(damping_work_lost_J=float(damping[ids].sum()),peak_abs_velocity_rad_s=float(abs(u).max()),
            rms_velocity_rad_s=float(np.sqrt((u*u).mean())),
            dominant_velocity_Hz=float(f[1+np.argmax(e[1:])]),damping_weighted_fraction_above_25Hz=float(e[f>25.].sum()/e.sum()))
    parts={k:row(ids) for k,ids in groups.items()}
    joints={m.joint(k+1).name:dict(damping_Nms_rad=float(z[k]),**row([k])) for k in range(29)}
    return dict(name=r['trace'],qhash=cfg['qhash'],groups=parts,joints=joints)
def compare(tag,mechanical):
    out=OUT/(tag+'.json')
    if out.exists():raise FileExistsError(out)
    cost=get(mechanical);pair=get(cost['pair'])
    rows={k:analyze(k,pair,cost) for k in ('relay','control')}
    def changes(field):
        return cost['rows']['relay']['midpoint'][field]-cost['rows']['control']['midpoint'][field]
    net=changes('actuator_J');visc=-changes('passive_J')
    data=dict(rows=rows,mechanical=mechanical,change_relay_minus_control_J=dict(
        net_actuator=net,viscous_loss=visc,all_constraints_loss=-changes('total_constraint_J')),
        notes=['Damping loss is minus the work of the simulated viscous torque using midpoint generalized rates.',
            'The full sum must equal the passive work magnitude in the separate dynamic replay.',
            'Spectral fractions use squared midpoint joint velocities weighted by damping. Parseval equality checked per DoF.',
            'Seven exact gait cycles at 500 Hz. Frequencies above 25 Hz exceed the Nyquist frequency of the 50 Hz training index.',
            'No trajectory is resampled and no frequency-dependent threshold enters acceptance.',
            'The simulated damping does not identify real actuator friction or electrical consumption.'])
    out.write_text(json.dumps(data,indent=2),encoding='utf8')
    print(tag,'change in net motor work %.3f J, change in damping loss %.3f J'%(net,visc))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('mechanical')
    compare(**vars(p.parse_args()))
