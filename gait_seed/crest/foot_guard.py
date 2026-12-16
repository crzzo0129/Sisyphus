"""Audit single-sample post-handoff loss in otherwise complete episodes."""
from relay_full import OUT,get
from relay_verify import open_case
import numpy as np
import argparse,hashlib,json

def load_run(name):
    z=get(name,'_validated');a=np.load(OUT/(name+'_audit.npz'));x=np.load(OUT/(name+'.npz'))
    c=get(name)
    assert z['hashes']['qpos']==c['qhash']==hashlib.sha256(x['qpos'].tobytes()).hexdigest()
    assert np.array_equal(x['t'],a['t'])
    assert np.max(abs(x['pad_N'].sum(axis=(1,2))-a['hand_N'].sum(axis=1)))<1.e-4
    assert np.max(abs(x['chest_N']-a['chest_N']))<1.e-4
    return dict(name=name,meta=c,t=x['t'],q=x['qpos'],v=x['qvel'],ctrl=x['ctrl'],guard=x['pad_delta'],
        load=a['hand_N'].sum(axis=1)+a['chest_N'],active=a['grade_ball']>=5.,foot=a['ground_N'][:,:2].sum(axis=1),
        tau=a['actuator_torque'],passed=z['passed'],checks=z['checks'])

def assess(tag,late,earlier,longer):
    out=OUT/(tag+'.json')
    if out.exists():raise FileExistsError(out)
    z,x,y=map(load_run,[late,earlier,longer])
    m,*_=open_case(late)
    def summary(r):
        weak=r['active']&(r['load']<10.)
        gaps=np.flatnonzero(weak)
        change=np.flatnonzero(abs(r['guard']).max(axis=1)>1.e-8)
        j,k=np.unravel_index(abs(r['guard']).argmax(),r['guard'].shape)
        return dict(qhash=r['meta']['qhash'],passed=r['passed'],
            failed=[h for h,v in r['checks'].items() if not v],
            gravity_samples=int(r['active'].sum()),weak_frame_time_s=r['t'][gaps].tolist(),
            weak_load_N=r['load'][gaps].tolist(),weak_foot_N=r['foot'][gaps].tolist(),
            correction_count=len(change),correction_time_s=r['t'][change].tolist(),
            peak_delta_rad=float(abs(r['guard'][j,k])),joint=m.joint(k+1).name,t_s=float(r['t'][j]),
            max_servo_elastic_torque_delta_Nm=float(abs(r['guard']*m.actuator_gainprm[:,0]).max()))
    rows={r['name']:summary(r) for r in (x,y,z)}
    for r in x,y:
        assert rows[r['name']]['failed']==['continuous_loading']
        assert len(rows[r['name']]['weak_frame_time_s'])==1
    assert z['passed'] and np.all(z['load'][z['active']]>=10.)
    assert z['meta']['relay']==x['meta']['relay']
    fields={k:(v,x['meta']['support'].get(k,0.)) for k,v in z['meta']['support'].items()
        if v!=x['meta']['support'].get(k,0.)}
    assert set(fields)=={'post_guard_depth_m'}
    i=np.flatnonzero((x['ctrl']!=z['ctrl']).any(axis=1))[0]
    assert np.array_equal(x['q'][:i+1],z['q'][:i+1]) and np.array_equal(x['v'][:i+1],z['v'][:i+1])
    assert np.max(abs(z['ctrl'][i]-x['ctrl'][i]-z['guard'][i]))<1.e-9
    assert np.array_equal(x['ctrl'][i,:15],z['ctrl'][i,:15])
    assert x['load'][i+1]<1.e-6 and z['load'][i+1]>=10.
    assert np.all(abs(z['guard'][i+1:])<1.e-8)
    profile=lambda r:dict(load_N=r['load'][i-2:i+4].tolist(),foot_N=r['foot'][i-2:i+4].tolist(),
                       arm_measured_Nm=r['tau'][i,15:].tolist())
    check=dict(time_s=float(z['t'][i]),index=int(i),matching_states=int(i+1),matching_prior_commands=int(i),
        profile_at_s=z['t'][i-2:i+4].tolist(),candidate=profile(z),base=profile(x),
        changed_support=fields,arm_target_delta_rad=z['guard'][i,15:].tolist(),
        peak_actuator_target_change_rad=float(abs(z['guard'][i]).max()),
        measured_torque_difference_Nm=float(abs(z['tau'][i]-x['tau'][i]).max()),
        first_next_load_with_N=float(z['load'][i+1]),first_next_load_without_N=float(x['load'][i+1]))
    data=dict(cases=rows,post_correction=check,
        note='Measured contact loads are computed in separate forward replays. Every run starts from rest. '
             'Matching state histories through the first affected action isolate one controller change. '
             'Later feedback can differ, with no claim of identical future commands.')
    out.write_text(json.dumps(data,indent=2),encoding='utf8')
    print(check['time_s'],check['peak_actuator_target_change_rad'],check['measured_torque_difference_Nm'],
          check['first_next_load_with_N'],check['first_next_load_without_N'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['tag','late','earlier','longer']:p.add_argument(k)
    assess(**vars(p.parse_args()))
