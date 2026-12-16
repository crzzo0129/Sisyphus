"""Cross-check raw contact normals and probe sensitivity to the start of the crown."""
from pathlib import Path
from relay_full import OUT,get
import hashlib,argparse,json,numpy as np

def measurements(tag):
    m=get(tag);v=get(tag,'_validated');a=get(tag,'_audit');z=get(tag,'_impact')
    assert m['qhash']==v['hashes']['qpos']==a['qpos_sha256']==z['qhash']
    data=np.load(OUT/(tag+'.npz'))
    audit=np.load(OUT/(tag+'_audit.npz'))
    assert np.array_equal(data['sole_metrics'][:,:,0],audit['ground_N'][:,:2])
    assert hashlib.sha256(data['qpos'].tobytes()).hexdigest()==m['qhash']
    assert len(v['checks'])==23
    ang=audit['normal_error_deg'];t=audit['t']
    high=audit['grade_ball']>17.99
    active=audit['grade_ball']>=5.
    pre=(t>=19.780)&(t<25.100)
    arms=audit['hand_N'].sum(axis=1)
    chest=audit['chest_N'];feet=audit['ground_N'][:,:2].sum(axis=1)
    contact=arms+chest
    def part(sel):
        return dict(seconds=float(sel.sum()*m['scene']['dt']),min_foot_N=float(feet[sel].min()),peak_foot_N=float(feet[sel].max()),
            min_upper_N=float(contact[sel].min()),upper_under10_frames=int(np.count_nonzero(contact[sel]<10.)),
            chest_normal_share=float(chest[sel].sum()/contact[sel].sum()),
            mean_chest_N=float(chest[sel].mean()),mean_two_hands_N=float(arms[sel].mean()),
            mean_trunk_deg=float(audit['torso_world_pitch'][sel].mean()),
            hand_slip_mm_s=float(1000.*audit['hand_force_times_slip'][sel].sum()/arms[sel].sum()),
            foot_slip_mm_s=float(1000.*audit['sum_force_times_slip'][sel,:2].sum()/feet[sel].sum()))
    d=dict(name=tag,qhash=m['qhash'],passed=v['passed'],failed=[k for k,f in v['checks'].items() if not f],
           apex_m=m['hill']['apex'],deck_m=m['hill']['apex']+m['hill']['bend'],timing=m['choice'],
           normal_error_peak_deg=a['max_normal_error_deg'],loaded_frames_bad_normal=int(np.sum(ang.max(axis=1)>2.)),
           bad_normals_per_body=a['normal_error_over_2deg'],abnormal_normal_peak_N=a['normal_error_peak_force_N'],
           loaded=part(active),highest=part(high),seven_cycles=part(pre),min_window_grade=float(audit['grade_ball'][pre].min()),
           half_cycle_p95_N=z['loaded_half_cycle_peak_N']['95'],peak_frame=z['loaded_frame_peak'],
           width_N=z['maximum_mean_N_for_ms'],terminal_lateral_mm=float(1000.*data['qpos'][-1,37]),
           axis_goal_error_mm=float(1000.*(v['ball_endpoint_m']-1.93)),
           planar_goal_error_mm=float(1000.*np.hypot(v['ball_endpoint_m']-1.93,data['qpos'][-1,37])))
    for k in ['frames','mass_kg','radius_m','elapsed','progress_m','height_gain_m','min_joint_rad','min_knee_rad',
            'max_torque_fraction','rollback_mm','max_lateral_mm','min_loaded_body_ball_N','min_sole_pair_N','min_ball_ground_N',
            'chest_start_s','chest_end_s','chest_duration_s','chest_max_N','plateau_time_s','both_feet_time_s','release_time_s',
            'continuous_stop_s','ball_endpoint_m','terminal_ball_max_mm_s','terminal_base_max_mm_s','actuator_corrections']:
        d[k]=v[k]
    return d

def compare(tag,first,second):
    out=OUT/(tag+'.json')
    if out.exists():raise FileExistsError(out)
    a=get(first);b=get(second)
    assert a['relay']['angle']==b['relay']['angle']==18.
    assert a['scene']==b['scene'] and a['gravity']==b['gravity'] and a['support']==b['support']
    differences={}
    for key in ('relay','hill','crossing','gains','gait'):
        if key in ('gait','gains'):
            diff=[{k:[v,h[k]] for k,v in g.items() if v!=h[k]} for g,h in zip(a[key],b[key])]
            changes=set(k for row in diff for k in row)
            assert changes<={'stop_cycle'}
        else:
            diff={k:[v,b[key][k]] for k,v in a[key].items() if v!=b[key][k]}
            assert set(diff)<=({'peak'} if key=='relay' else {'apex'})
        differences[key]=diff
    d=dict(first=measurements(first),second=measurements(second),changed_parameters=differences,
           comments='Full simulations with the same control settings and grade limits. The start station of the round '
               'crest changes the physical terrain, planning and phase of touchdown at the tangent. This sensitivity '
               'test is not a claim of terrain-invariant success. The automatic final step count may differ.')
    out.write_text(json.dumps(d,indent=2),encoding='utf8')
    print(first,d['first']['failed'],second,d['second']['failed'],differences)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('first');p.add_argument('second')
    compare(**vars(p.parse_args()))
