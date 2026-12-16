"""Eight forward steps, a loaded turn, then rear-facing uphill walking."""
from run_dual_entry import *
from clockcut import crop_reference

def build_long(case):
    s,servos=dual_controller(case)
    if 'trim' in case:crop_reference(s,case['trim'])
    return s,servos

def progress(r):
    ticks=r.s.cuts*r.s.k
    bounds=[0]+list(ticks)
    x=r.qpos[:r.k+1,36]*1000.
    m=np.maximum.accumulate(x)
    j=int(np.argmax(m-x))
    i=int(np.argmax(x[:j+1]))
    p=groups(r)
    k=ticks[0]
    cells={side:np.sum(p[side][:k]>.25,axis=1) for side in ('left','right')}
    h=np.asarray(r.s.limits)
    ratios=np.abs(r.tau[:r.k])/h
    slices=[]
    for a,b in zip(bounds[:-1],bounds[1:]):
        samples=x[a:b+1]
        slices.append(dict(start_s=r.t[a],end_s=r.t[b],gain_mm=x[b]-x[a],
            max_decline_from_phase_peak_mm=np.max(np.maximum.accumulate(samples)-samples),
            running_decline_at_end_mm=m[b]-x[b],end_speed_mm_s=np.linalg.norm(r.qvel[b,35:38])*1e3))
    lifts={}
    for f,side in enumerate(('left','right')):
        picks=(r.foot[:k,f,2]<1.)&(r.sole[:k,f,2]>.004)
        lifts[side]=[dict(start_s=r.t[a],end_s=r.t[b],height_mm=1000.*np.max(r.sole[a:b,f,2]),
                        distance_mm=1000.*(r.sole[b-1,f,0]-r.sole[a,f,0])) for a,b in segments(picks) if b-a>=10]
    return dict(phases=slices,global_rollback_mm=m[j]-x[j],peak_s=r.t[i],trough_s=r.t[j],
        approach_lifts=lifts,approach_mean_load_N={s:p[s][:k].sum(axis=1).mean() for s in cells},
        both_palms_at_least_five_cells_fraction=np.mean(np.minimum(cells['left'],cells['right'])>=5),
        nine_cells_fraction={s:np.mean(w==9) for s,w in cells.items()},
        approach_torque_peak=np.max(ratios[:k]),overall_torque_peak=np.max(ratios))

def reproduce(key='long30',geometry=True):
    case=load_case(key);name='run_'+key
    s,servo=build_long(case)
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
    parser.add_argument('case',nargs='?',default='long30')
    parser.add_argument('--fast',action='store_true',help='omit mesh and separation probes')
    args=parser.parse_args()
    reproduce(args.case,geometry=not args.fast)
