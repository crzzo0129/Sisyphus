"""Retimed chest and shoulder motion during the loaded eight-step ascent."""
from run_long import *
from timing import retime

def build_rapid(spec):
    case=load_case(spec['source'])
    s,sv=build_long(case)
    retime(s,spec['timing'])
    case['reference_sha256']=spec['reference_sha256']
    return case,s,sv

def reproduce(key='rapid30',geometry=True):
    case=load_case(key);name='run_'+key
    case,s,servo=build_rapid(case)
    r=s.trial(servo,name)
    t=r.rep
    if t['steps']!=t['target'] or t['low_load_fraction']>0. or t['other_impulses_Ns']:
        raise RuntimeError('Incomplete motion, contact loss or extra impulse')
    report=certify(name,geometry=geometry)
    report['support']=summarize(name)
    report['torso_contacts']=torso_contacts(r)
    report['entry']=report_entry(r,len(case['prefix']))
    report['ascent']=progress(r)
    report['back_segment']=back_report(name,start=s.cuts[-3]*s.step)
    if geometry:report['loaded_stl_pairs']=check(name)
    report['digest_match']={k:report['sha256'][k]==v for k,v in case['reference_sha256'].items()}
    print('Exact trajectory digests:',report['digest_match'])
    dump(OUT/(name+'_verified.json'),report)
    if report['external'] or report['replay_max_q_err']>1e-9 or report['replay_max_v_err']>1e-8 or report['replay_max_force_err']>1e-6:
        raise RuntimeError('External load or inconsistent replay')
    permitted={'chest_pad','back_guard','right_shoulder_roll_link','right_shoulder_yaw_link'}
    permitted.update(side+'_pad_'+str(i) for side in ('left','right') for i in range(9))
    if set(t['impulses_Ns'])-permitted:raise RuntimeError('Unplanned load path')
    if t['tau_ratio']>1.00001 or t['min_joint_margin']<0. or report['torso_contacts']['minimum_support_N']<20.:
        raise RuntimeError('Torque, joint or support test failed')
    if t['end_speed']>.005 or abs(t['torso_deg'][-1]-180.)>6. or min(abs(t['foot_deg'][-1]))<170.:
        raise RuntimeError('Did not finish the turn and stop')
    if geometry:
        minimum=min([v[0] for v in report['self_gaps_mm']]+[14.])
        if minimum<case['clearance_threshold_mm'] or any(row['stl_contact_fraction']<1. for row in report['loaded_stl_pairs'].values()):
            raise RuntimeError('Self-clearance or original mesh check failed')
    if t['sphere_mm'][0]<case['target_distance_mm']:raise RuntimeError('Insufficient progress')
    entry=report['entry']['approach']
    if entry['displacement_mm'][0]<case['minimum_approach_mm'] or entry['both_above_5N_fraction']<.99:
        raise RuntimeError('Insufficient two-hand approach')
    if any(len(rows)<4 for rows in report['ascent']['approach_lifts'].values()):
        raise RuntimeError('Too few loaded walking steps')
    if report['ascent']['global_rollback_mm']>=case['maximum_rollback_mm']:
        raise RuntimeError('Excessive peak-to-trough decline')
    print('Opening mm and largest decline mm:',entry['displacement_mm'][0],report['ascent']['global_rollback_mm'])
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case',nargs='?',default='rapid30')
    parser.add_argument('--fast',action='store_true',help='omit mesh and separation probes')
    args=parser.parse_args()
    reproduce(args.case,geometry=not args.fast)
