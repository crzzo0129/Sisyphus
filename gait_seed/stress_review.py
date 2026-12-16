"""Read stress logs and raw state, preserving the original task criteria.

The historical stop criterion is on the initial x component. Also expose
true upper-plane tangent and 3-D speed. Failed trials retain their metrics.
"""
import argparse,hashlib,json
import numpy as np
from scene import OUT

def one(case):
    read=lambda suffix:json.loads((OUT/(case+suffix+'.json')).read_text(encoding='utf8'))
    meta=read('');test=read('_test');r=test['metrics']
    s=np.load(OUT/(case+'.npz'))
    q=s['qpos'];v=s['qvel'];dt=meta['scene']['dt']
    if hashlib.sha256(q.tobytes()).hexdigest()!=meta['qhash']:raise ValueError('Mismatched qpos.')
    assert test['actual']==meta['scene']
    terminal=v[-round(.5/dt):,35:38]
    delta=np.deg2rad(meta['grade']['final_deg']-meta['grade']['initial_deg'])
    tangent=np.array([np.cos(delta),0.,np.sin(delta)])
    N=s['pad_N'].sum(axis=2).max(axis=1)
    soles=s['sole_metrics']
    F=soles[:,:,0].sum(axis=1)
    if abs(F.min()-r['foot_min_N'])>1.e-6 or abs(N.min()-r['stronger_min_N'])>1.e-6:
        raise ValueError('Contact records changed.')
    g=meta['gait']
    moving=(s['t']>=g['start']+g['ramp'])&(s['t']<g['start']+g['stop_cycle']*2.*g['step_t'])
    end3d=float(np.max(np.linalg.norm(terminal,axis=1))*1000.)
    endx=float(np.max(abs(terminal[:,0]))*1000.)
    endt=float(np.max(abs(terminal@tangent))*1000.)
    return dict(tag=case,source=test['source'],change=test['change'],complete=r['complete'],
        task_success=r['success'],continuous=r['continuous'],
        continuous_with_3d_stop=bool(r['continuous'] and end3d<10.),
        duration_s=len(q)*dt,advance_x_m=r['delta_x_m'],rollback_x_mm=1000.*r['rollback_x_m'],
        lateral_mm=1000.*r['max_abs_y_m'],final_x_mm_s=endx,
        final_3d_mm_s=end3d,final_tangent_mm_s=endt if r['complete'] else None,
        command_fraction=r['command_ratio_max'],knee_min_rad=float(q[:,[10,16]].min()),
        walking_sole_slip_mm_s=float(1000.*soles[moving,:,1].sum()/soles[moving,:,0].sum()),
        min_stronger_hand_N=float(N.min()),min_combined_foot_N=float(F.min()),
        weak_hand_ms=float(1000.*dt*np.sum(N<10.)),weak_foot_ms=float(1000.*dt*np.sum(F<10.)),
        extra_N=r['max_extra_N'],min_joint_rad=r['limit_margin_rad'],qhash=meta['qhash'])

def review(group,expected=None):
    items=[]
    for row in (OUT/(group+'.jsonl')).read_text(encoding='utf8').splitlines():
        items.append(one(json.loads(row)['tag']))
    if expected is not None and len(items)!=expected:raise ValueError('Incomplete trial set.')
    if len(set(r['tag'] for r in items))!=len(items):raise ValueError('Duplicated trial.')
    results=dict(group=group,trials=len(items),
        criteria='Historical task gate uses the final half-second x speed below 10 mm/s. Continuous adds the per-step 10 N palm and total foot requirement. A separate sensitivity check replaces the scalar speed test by a stronger 3-D limit at the same threshold.',
        task=sum(r['task_success'] for r in items),continuous=sum(r['continuous'] for r in items),
        continuous_with_3d_stop=sum(r['continuous_with_3d_stop'] for r in items),records=items)
    if all(r['continuous'] for r in items):
        lo=['advance_x_m','min_joint_rad','min_stronger_hand_N','min_combined_foot_N','knee_min_rad']
        hi=['command_fraction','rollback_x_mm','lateral_mm','final_x_mm_s','final_tangent_mm_s','final_3d_mm_s','walking_sole_slip_mm_s']
        results['minimum']={k:min(r[k] for r in items) for k in lo}
        results['maximum']={k:max(r[k] for r in items) for k in hi}
    (OUT/(group+'_review.json')).write_text(json.dumps(results,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in results.items() if k not in ('criteria','records')},indent=2))
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('group',nargs='+');p.add_argument('--expected',type=int)
    a=p.parse_args()
    for group in a.group:review(group,a.expected)
