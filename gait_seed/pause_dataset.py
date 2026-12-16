"""Correct the pause-aware phase of the reference, preserving raw exports.

Use this export for the deliberate stop and subsequent departure. The frozen
single-push ramp exporter advances phase continuously during a mid-course hold.
"""
import argparse,json
import numpy as np
from scene import OUT
from walk import clock,swing_path

def export(name,hz=50):
    meta=json.loads((OUT/(name+'.json')).read_text())
    ref=OUT/f'{name}_reference_{hz}hz.npz'
    raw=np.load(OUT/f'{name}.npz')
    data=dict(np.load(ref));info=json.loads(str(data['meta']))
    if meta['qhash']!=info['qhash']:raise ValueError('Mismatched reference.')
    pa=meta['pause'];g=meta['gait'];h=meta['gait_end'];p=meta['relaunch']
    t=raw['t'];period=2.*g['step_t']
    if p['ramp']!=g['ramp']:raise ValueError('Support the selected standard restart ramp only.')
    start=g['start'];r=g['ramp'];a=period*pa['first_cycles'];b=a+period*pa['hold_cycles']
    c=b+period*pa['final_cycles']
    if not np.isclose(c,g['stop_cycle']*period):raise AssertionError('Cycle schedule mismatch.')
    u=np.array([clock(x,r)-clock(x-a,r)+clock(x-b,r)-clock(x-c,r) for x in t-start])
    first_brake=start+a;second_start=start+b;final_brake=start+c
    limits=[start,start+r,first_brake,first_brake+r,second_start,second_start+r,final_brake,final_brake+r]
    stages=np.searchsorted(limits,t+1.e-10,side='right')
    labels=['initial_hold','first_start','first_walk','first_brake','intermediate_hold',
            'restart','second_walk','final_brake','final_hold']
    phase=(u/period)%1.
    phase[np.abs(phase-1.)<1.e-10]=0.
    phase[np.abs(phase)<1.e-10]=0.
    for state in (0,4,8):
        if np.max(abs(phase[stages==state]))>1.e-9:raise AssertionError('Nonzero stopped phase.')
    blend=raw['blend']
    ds=g['double']+(h['double']-g['double'])*blend
    weights=np.array([[swing_path(ti,g['step_t'],d,i)[-1] for i in (0,1)] for ti,d in zip(u,ds)])
    err=float(abs(weights-raw['w_foot']).max())
    if err>1.e-8:raise AssertionError('Incorrect recorded stance share.')
    j=np.arange(len(data['t']))*info['stride']
    assert np.array_equal(t[j],data['t'])
    data['phase']=phase[j]
    data['phase_sin_cos']=np.column_stack((np.sin(phase[j]*2*np.pi),np.cos(phase[j]*2*np.pi)))
    data['stage_id']=stages[j].astype(np.int8)
    data['stage_start_s']=np.array([0.,*limits])
    data['phase_time_s']=u[j]
    info.update(phase='First substep phase. Held at zero during all three scheduled holds.',
                stage_labels=labels,stage_boundaries_s=limits,
                phase_time_s='Integral of scheduled forward gait-clock rate across both walks.',
                foot_phase_share_max_error=err,all_steps_verified=len(t))
    data['meta']=json.dumps(info)
    target=OUT/f'{name}_pause_reference_{hz}hz'
    np.savez_compressed(str(target)+'.npz',**data)
    (OUT/(target.name+'.json')).write_text(json.dumps(info,indent=2),encoding='utf8')
    print(target.name,info['intervals'],np.bincount(data['stage_id']).tolist(),err)
    return info

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('--hz',type=int,default=50)
    a=p.parse_args();export(a.name,a.hz)
