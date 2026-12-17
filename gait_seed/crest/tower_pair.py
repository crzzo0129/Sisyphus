"""A predeclared seven-cycle contrast within the upper straight.

The fixed gait-phase limits do not depend on measured forces. Each run
is separately subjected to the same full acceptance checks. This compares
whole strategies and is not an isolation of addition of one contact.
"""
from relay_full import get,OUT
from relay_study import row
from load_audit import measure
from tower import Climb,Return
from dataclasses import asdict
import argparse,hashlib,json,numpy as np

def contrast(tag,relay,control):
    target=OUT/(tag+'.json')
    if target.exists():raise FileExistsError(target)
    a,b=get(relay),get(control)
    assert not a.get('palms_only',False) and b['palms_only']
    for k in ('relay','hill','scene','crossing','gravity','finish','recovery','offsets',
              'support','preload','gains','stop_delay_cycles','nominal_mass'):
        assert a[k]==b[k],k
    assert asdict(Climb(**a['climb_support']))==asdict(Climb(**b['climb_support']))
    assert asdict(Return(**a['late_balance']))==asdict(Return(**b['late_balance']))
    for x,y in zip(a['gait'],b['gait']):
        assert all(x[k]==y[k] for k in x if k!='stop_cycle')
    assert get(relay,'_validated')['passed'] and get(control,'_validated')['passed']
    scene=(OUT/(relay+'_scene.xml')).read_bytes()
    assert scene==(OUT/(control+'_scene.xml')).read_bytes()
    cfg=a['relay'];g=a['gait'][0];dt=a['scene']['dt']
    origin=g['start']+.5*g['ramp'];period=2.*g['step_t']
    lo=cfg['back']-12;hi=cfg['back']-5
    t0=round(origin+lo*period,8);t1=round(origin+hi*period,8)
    assert lo>cfg['first']+cfg['close'] and hi-lo==7
    before=round(origin+cfg['first']*period-.50,8)
    cut=round(before/dt);limit=round(a['support']['to_s']/dt)
    x,y=(np.load(OUT/(n+'.npz')) for n in (relay,control))
    fields=['qpos','qvel','ctrl','tau','pad_N','sole_metrics','chest_N','w_foot',
            'w_hand','moment_cost','heel_toe_gap_m','pad_delta','sole_cap_N']
    checks={k:bool(np.array_equal(x[k][:cut],y[k][:cut])) for k in fields}
    assert all(checks.values()) and np.array_equal(x['qpos'][cut],y['qpos'][cut])
    assert np.array_equal(x['w_foot'][:limit],y['w_foot'][:limit])
    assert np.array_equal(x['sole_cap_N'][:limit],y['sole_cap_N'][:limit])
    assert y['chest_N'].max()<1.e-6
    results={};loads={}
    for treatment,n in [('relay',relay),('control',control)]:
        r=row(n,t0,t1)
        loads[treatment]=measure(n,t0,t1)
        assert r['frames']==round(7*period/dt)==loads[treatment]['n']
        assert r['qhash']==loads[treatment]['qhash']
        i,j=round(t0/dt),round(t1/dt)
        s=np.load(OUT/(n+'_audit.npz'))
        onset=s['ground_N'][i:j,:2]>1.e-8
        grades=s['contact_grade_deg'][i:j,:2]
        close=np.all((np.abs(grades-cfg['angle'])<1.e-5)|(~onset),axis=1)
        ball=np.abs(s['contact_grade_deg'][i:j,2]-cfg['angle'])<1.e-5
        r.update(foot_and_ball_nominal_contact_angle_fraction=float(np.mean(close&ball)),
                 both_foot_peak_N=float(s['ground_N'][i:j,:2].sum(axis=1).max()))
        results[treatment]=r
    changes={}
    for k,group in results['relay']['joint_metrics'].items():
        other=results['control']['joint_metrics'][k]
        changes[k]={f:group[f]/other[f]-1. for f in ('peak_abs_Nm','rms_Nm','positive_J','absolute_J') if other[f]>0.}
    data=dict(cycles=7,cycle_limits=[lo,hi],before_s=before,same_history=checks,matched_initial_steps=cut,
        support_cap_schedule_steps=limit,same_xml_hash=hashlib.sha256(scene).hexdigest(),pilot=b['pilot'],
        landing=b.get('lateral'),sustained=b.get('sustain'),loads=loads,**results,relative_change_relay_vs_control=changes,
        notes=['Fixed phase from 12 complete cycles before planned withdrawal to 5 cycles before it.',
               'Both runs share terrain, physical contacts, arm and foot geometry, actuator settings, initial history and nominal support caps.',
               'Contact-angle fractions are per-body measured normal-load-weighted values. The independent palm_contact report additionally rejects any second geometric ground face.',
               'Actuator work integrates signed torque times measured joint travel. Positive values exclude regeneration and electrical losses.'])
    target.write_text(json.dumps(data,indent=2),encoding='utf8')
    print(tag,'prefix',cut,'window',t0,t1)
    for name,r in results.items():print(name,r['positive_joint_J_per_rise_m'],r['mean_robot_effort_N'],r['chest_rolling_fraction'])
    return data

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('relay');p.add_argument('control')
    contrast(**vars(p.parse_args()))
