"""Matched leg controller and hands-only comparison in a single physical world."""
from relay_full import OUT,get
from relay_study import compare
from pathlib import Path
import numpy as np
import json,argparse,hashlib

def evaluate(tag,exchange,hands):
    a=get(exchange);b=get(hands)
    assert a['support']==b['support'] and a['relay']==b['relay']
    assert a['gains']==b['gains']
    for g0,g1 in zip(a['gait'],b['gait']):
        assert all(g0[k]==g1[k] for k in g0 if k!='stop_cycle')
    x=np.load(OUT/(exchange+'.npz'));y=np.load(OUT/(hands+'.npz'))
    h=a['support'];limit=round(h['to_s']/a['scene']['dt'])
    cap=hashlib.sha256(x['sole_cap_N'][:limit].tobytes()).hexdigest()
    assert np.array_equal(x['w_foot'][:limit],y['w_foot'][:limit])
    assert np.array_equal(x['sole_cap_N'][:limit],y['sole_cap_N'][:limit])
    metrics=compare(tag,exchange,hands)
    before=round(metrics['before_s']/a['scene']['dt'])
    assert np.array_equal(x['moment_cost'][:before],y['moment_cost'][:before])
    assert np.array_equal(x['heel_toe_gap_m'][:before],y['heel_toe_gap_m'][:before])
    assert float(y['chest_N'].max())<1.e-6
    def row(name,summary):
        z=get(name,'_validated');f=get(name,'_impact')
        assert z['passed'] and z['hashes']['qpos']==f['qhash']==summary['qhash']
        y=np.load(OUT/(name+'_audit.npz'));t=y['t']
        sel=(t>=summary['start_s'])&(t<summary['stop_exclusive_s'])
        support=y['ground_N'][:,:2].sum(axis=1)
        return dict(window_foot_max_N=float(support[sel].max()),
             max_foot_N=f['loaded_pair_N']['100'],foot_step_peak_p95_N=f['loaded_half_cycle_peak_N']['95'],
             foot_mean_slip_mm_s=z['physical_summary']['gravity_loaded']['physical_foot_slip_mm_s'],
             min_joint_margin_rad=z['min_joint_rad'],min_knee_rad=z['min_knee_rad'],max_torque_fraction=z['max_torque_fraction'],
             progress_m=z['progress_m'],height_gain_m=z['height_gain_m'],end_position_m=z['ball_endpoint_m'],
             terminal_speed_mm_s=z['terminal_ball_max_mm_s'])
    metrics.update(leg_settings=a['support'],support_caps_sha256=cap,matched_nominal_foot_samples=limit,
             approach_extra_checks=['moment_cost','heel_toe_gap_m'],
             comparison_note='Same foot regularization, force limits, ankle guard schedule and arm guard timings. '
               'Measured torques and support reactions can differ. Motion and upper-body control change with the strategy.',
             hand_only_whole=row(hands,metrics['control']),exchange_whole=row(exchange,metrics['relay']))
    (OUT/(tag+'.json')).write_text(json.dumps(metrics,indent=2),encoding='utf8')
    return metrics

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('exchange');p.add_argument('hands')
    a=p.parse_args();evaluate(a.tag,a.exchange,a.hands)
