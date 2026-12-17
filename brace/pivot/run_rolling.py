"""Reproduce and audit the 12° uphill turn with a compliant sphere pair."""
from run_long import *
from sphere_contact import contact_model,shoulder_clearance
from certify import digest

def model_for(base,spec):
    s=contact_model(base,tau=spec['tau'],impedance=spec['impedance'],dt=spec['dt'])
    return shoulder_clearance(s,spec.get('arm_adjustments',[]))

def verify_record(r,name,spec,case,geometry=True):
    s=r.s
    t=r.rep
    report=certify(name,geometry=geometry)
    report['simulation']=t
    report['support']=summarize(name)
    report['torso_contacts']=torso_contacts(r)
    report['entry']=report_entry(r,len(case['prefix']))
    report['ascent']=progress(r)
    report['initial_q_sha256']=digest(r.qpos[0])
    if t['steps']==t['target']:
        back=back_report(name,start=s.cuts[-3]*s.step,save=False)
        n=round(.5/s.dt)
        back['last_half_mm']=1e3*np.ptp(r.qpos[-n-1:,36:38],axis=0)
        report['back_segment']=back
        dump(OUT/(name+'_back.json'),back)
    if geometry:report['loaded_stl_pairs']=check(name)
    ref=spec.get('reference_sha256',{})
    report['digest_match']={k:report['sha256'][k]==v for k,v in ref.items()}
    issues=report['failures']=[]
    if ref and not all(report['digest_match'].values()):issues.append('digest')
    if t['steps']!=t['target'] or t['low_load_fraction']>0. or t['other_impulses_Ns']:issues.append('contact')
    if not report['sphere_ground']['accepted']:issues.append('ground')
    if report['external'] or report['replay_max_q_err']>1e-9 or report['replay_max_v_err']>1e-8 or report['replay_max_force_err']>1e-6:
        issues.append('replay')
    permitted={'chest_pad','back_guard','right_shoulder_roll_link','right_shoulder_yaw_link'}
    permitted.update(side+'_pad_'+str(i) for side in ('left','right') for i in range(9))
    if set(t['impulses_Ns'])-permitted:issues.append('unplanned support')
    if t['tau_ratio']>1.00001 or t['min_joint_margin']<0. or report['torso_contacts']['minimum_support_N']<20.:
        issues.append('limit')
    if t['end_speed']>.005 or abs(t['torso_deg'][-1]-180.)>6. or min(abs(t['foot_deg'][-1]))<170.:
        issues.append('turn and stop')
    if geometry:
        minimum=min([v[0] for v in report['self_gaps_mm']]+[14.])
        if minimum<case['clearance_threshold_mm']:issues.append('self clearance')
        if any(row['stl_contact_fraction']<1. for row in report['loaded_stl_pairs'].values()):issues.append('shoulder mesh')
    if t['sphere_mm'][0]<case['target_distance_mm']:issues.append('progress')
    entry=report['entry']['approach']
    if entry['displacement_mm'][0]<case['minimum_approach_mm'] or entry['both_above_5N_fraction']<.99:issues.append('approach')
    if any(len(rows)<4 for rows in report['ascent']['approach_lifts'].values()):issues.append('steps')
    if report['ascent']['global_rollback_mm']>=case['maximum_rollback_mm']:issues.append('rollback')
    print(name,'matched',report['digest_match'],'failures',issues,flush=True)
    dump(OUT/(name+'_verified.json'),report)
    return report

def reproduce_rolling(keys=('rolling30',),geometry=True):
    case=load_case('long30')
    base,sv=build_long(case)
    results=[]
    for key in keys:
        spec=load_case(key)
        s=model_for(base,spec)
        name='run_'+key
        r=s.trial(sv,name)
        if r.rep['steps']!=r.rep['target']:raise RuntimeError('Tracking failed')
        if not np.array_equal(r.qpos[0],base.x0[0]) or np.any(r.qvel[0]):raise RuntimeError('Initial state changed')
        results.append(verify_record(r,name,spec,case,geometry))
        del r
    for key,report in zip(keys,results):
        if report['failures'] and not load_case(key).get('diagnostic',False):
            raise RuntimeError('See the generated reports')
        if report['failures']:print(key,'diagnostic failed acceptance',report['failures'])
    return results

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases',nargs='*',default=['rolling30'])
    parser.add_argument('--fast',action='store_true',help='omit original-mesh and separation probes')
    args=parser.parse_args()
    reproduce_rolling(args.cases,geometry=not args.fast)
