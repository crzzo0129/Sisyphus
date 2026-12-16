"""Join physical stop results without replacing a failed run or changing criteria."""
from adaptive_stop import *
import hashlib

def get(tag,key=''):
    return json.loads((OUT/(tag+key+'.json')).read_text(encoding='utf8'))

def item(tag,group):
    meta=get(tag)
    result=meta['results'];scene=meta['scene']
    adaptive=meta.get('adaptive')
    screen=meta.get('score',{})
    assert result['steps']>0
    accepted=None
    if (OUT/(tag+'_validated.json')).exists():
        report=get(tag,'_validated')
        if not report['hashes']['qpos']==meta['qhash']:raise ValueError('Mismatched audit.')
        accepted=report['passed']
    if not screen and accepted is None:raise ValueError('No screening or validated data for '+tag)
    chose=adaptive.get('choice') if adaptive else None
    target=Target()
    if adaptive:
        ctl=Target(**adaptive['target'])
        if abs(ctl.station-target.station)>1.e-9 or abs(ctl.tolerance-target.tolerance)>1.e-9:
            raise ValueError('Different target zone.')
    full=screen.get('finished_and_still',accepted)
    supported=screen.get('continuous_screen',accepted)
    final=float(result['ball_onto_deck_m']);err=final-target.station
    underway=bool(full and abs(err)<=target.tolerance)
    out=dict(policy=group,trace=tag,qhash=meta['qhash'],physical_mass_kg=scene['mass'],physical_rho_mm=scene['rolling']*1e3,
        upper_angle_deg=meta['hill']['high_deg'],duration_s=result['duration_s'],
        nominal_mass_kg=meta.get('nominal_controller',scene)['mass'],
        nominal_rho_mm=meta.get('nominal_controller',scene)['rolling']*1.e3,
        estimated_damping_s_inv=chose.get('estimated_rate_s_inv') if chose else None,
        predicted_endpoint_m=chose.get('predicted_endpoint_m') if chose else None,
        used_cycles=chose.get('final_cycles') if chose else (None if adaptive else meta['gait'][0]['stop_cycle']),
        completed=full,supported=supported,rolling_progress_m=final,
        stopped_at_m=final if full else None,endpoint_error_mm=(1000.*err if full else None),
        stopped_in_zone=underway,stopped_in_zone_with_support=bool(underway and supported),
        physical_verification=accepted,zone_verified=bool(accepted and underway),
        minimum_combined_foot_N=result['foot_min_N'],min_joint_margin_rad=result['min_joint_rad'],
        min_knee_rad=result['min_knee_rad'],max_unplanned_contact_N=result['unexpected_N'])
    if accepted is not None:
        out['min_hand_ge5_N']=report['min_hand_at_grade_ge5_N']
        out['footprint_on_deck_m']=report['feet_terminal_deck_clearance_m']
        out['last_second_ball_peak_mm_s']=report['final_second_ball_speed_peak_mm_s']
        out['head_clearance_mm']=report['sphere_min_mm']['head']
    return out

def summary(rows):
    mask=lambda k:sum(bool(row[k]) for row in rows)
    err=[abs(z['endpoint_error_mm']) for z in rows if z['completed']]
    return dict(count=len(rows),completed=mask('completed'),supported=mask('supported'),
                zone=mask('stopped_in_zone'),zone_with_support=mask('stopped_in_zone_with_support'),
                zone_verified=mask('zone_verified'),mean_absolute_mm_among_completed=float(np.mean(err)) if err else None,
                max_absolute_mm_among_completed=max(err) if err else None)

def compare(output,original,adaptive,fixed=None):
    rows=[item(z,'original') for z in original]+[item(z,'adaptive') for z in adaptive]
    fixed=fixed or []
    rows+=[item(z,'fixed_count_with_guards') for z in fixed]
    stats={g:summary([z for z in rows if z['policy']==g]) for g in sorted({z['policy'] for z in rows})}
    info=dict(target_m=Target().station,tolerance_m=Target().tolerance,records=rows,summary=stats,
        definitions='Physical mass and rolling parameters vary. The nominal estimator and the upstream controller retain 30 kg and 15 mm. The zone concerns center x relative to the level-plateau boundary. A failed run has no terminal error and still counts in all denominators. Physical verification is independent of the preliminary screen.')
    (OUT/(output+'.json')).write_text(json.dumps(info,indent=2),encoding='utf8')
    for z in rows:print(z['policy'],z['trace'],z['used_cycles'],z['endpoint_error_mm'],z['stopped_in_zone'],z['physical_verification'])
    print(stats)
    return info

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name')
    p.add_argument('--baseline',nargs='*',default=['crest17b','tilt_mass_00','tilt_mass_01','tilt_roll_02','tilt_roll_03'])
    p.add_argument('--adaptive',nargs='*',default=['liveN_00','liveM_01','liveM_02','liveR_03','liveR_04'])
    p.add_argument('--fixed',nargs='*')
    a=p.parse_args();compare(a.name,a.baseline,a.adaptive,a.fixed)
