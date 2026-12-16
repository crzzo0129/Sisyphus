"""Approach with both palms before the single-hand turn at 12 degrees."""
from run_steep_turn import *
from loaded_report import intervals

def dual_controller(case):
    spec=load_case(case['parent'])
    prefix=case['prefix']
    start=len(prefix)
    spec['stages']=prefix+spec['stages']
    spec['target_adjustments']=[[i+start,*v] for i,*v in spec['target_adjustments']]
    spec['initial_ball_y_m']=case['initial_ball_y_m']
    s,sv=steep_controller(spec)
    for i,stage in enumerate(prefix):
        if 'landing' in stage:sv[i]=Servo(**stage['landing'])
    for row in case.get('corrections',[]):
        begin=row['start']
        u=np.asarray(row['delta'])
        if u.shape[1]!=29:raise ValueError('Expected joint target corrections')
        s.u[begin:begin+len(u)]+=u
    for row in case['translations']:
        # Translation of a reference sequence in the slope frame. This
        # does not change the model, contacts or live simulator state.
        k=s.cuts[row['after']-1]
        s.q[k:,:2]+=row['xy']
        s.q[k:,36:38]+=row['xy']
    return s,sv

def groups(rec):
    parts={'right':['right_pad_'+str(i) for i in range(9)],'left':['left_pad_'+str(i) for i in range(9)],
        'chest':['chest_pad'],'shoulder':['right_shoulder_roll_link','right_shoulder_yaw_link'],'back':['back_guard']}
    mesh={k:rec.pressure[:rec.k,[rec.s.names.index(label) for label in labels]] for k,labels in parts.items()}
    return mesh

def report_entry(rec,n):
    p=groups(rec);F={k:z.sum(axis=1) for k,z in p.items()}
    dt=rec.dt
    times=rec.t
    first=rec.s.cuts[0]*rec.s.k
    release=rec.s.cuts[n-1]*rec.s.k
    before=rec.s.cuts[n]*rec.s.k
    dual=(F['left']>5.)&(F['right']>5.)
    intervals_s={k:intervals(times,v>5.) for k,v in F.items()}
    overlap={}
    for a,b in [('right','left'),('left','chest'),('chest','shoulder'),('shoulder','back')]:
        overlap[a+'_'+b]=float(dt*np.count_nonzero((F[a]>5.)&(F[b]>5.)))
    def phase(i,j):
        x=rec.qpos[i:j+1,36:38]*1e3
        return dict(start_s=i*dt,end_s=j*dt,displacement_mm=x[-1]-x[0],
            rollback_mm=np.max(np.maximum.accumulate(x[:,0])-x[:,0]),
            end_ball_speed_mm_s=1e3*np.linalg.norm(rec.qvel[j,35:38]),
            both_above_5N_fraction=np.mean(dual[i:j]),min_total_contact_N=np.min(rec.pressure[i:j].sum(axis=1)),
            arm_force_min_N={k:np.min(F[k][i:j]) for k in ('left','right')},
            first_foot_mm=rec.sole[i,:,:2]*1e3,last_foot_mm=rec.sole[j-1,:,:2]*1e3,
            active_cell_counts={k:np.bincount(np.sum(p[k][i:j]>.25,axis=1),minlength=10) for k in ('left','right')})
    result=dict(load_over_5N_s=intervals_s,simultaneous_over_5N_s=overlap,
        exchange=phase(0 if n==1 else first,release),single_palm_pivot=phase(release,before))
    if n>1:result['approach']=phase(0,first)
    return result

def reproduce_dual(key='dualstart',geometry=True):
    case=load_case(key);name='run_'+key
    s,servo=dual_controller(case)
    r=s.trial(servo,name)
    if r.rep['steps']!=r.rep['target'] or r.rep['low_load_fraction']>0. or r.rep['other_impulses_Ns']:
        raise RuntimeError('Incomplete motion, contact loss or extra impulse')
    report=certify(name,geometry=geometry)
    report['support']=summarize(name)
    report['torso_contacts']=torso_contacts(r)
    report['entry']=report_entry(r,len(case['prefix']))
    report['back_segment']=back_report(name,start=s.cuts[-3]*s.step)
    if geometry:report['loaded_stl_pairs']=check(name)
    report['digest_match']={k:report['sha256'][k]==v for k,v in case['reference_sha256'].items()}
    print('Exact trajectory digests:',report['digest_match'])
    dump(OUT/(name+'_verified.json'),report)
    if report['external'] or report['replay_max_q_err']>1e-9 or report['replay_max_v_err']>1e-8 or report['replay_max_force_err']>1e-6:
        raise RuntimeError('External load or inconsistent replay')
    permitted={'chest_pad','back_guard','right_shoulder_roll_link','right_shoulder_yaw_link'}
    permitted.update(side+'_pad_'+str(i) for side in ('left','right') for i in range(9))
    if set(r.rep['impulses_Ns'])-permitted:raise RuntimeError('Unplanned load path')
    if r.rep['tau_ratio']>1.00001 or r.rep['min_joint_margin']<0. or report['torso_contacts']['minimum_support_N']<20.:
        raise RuntimeError('Torque, joint or support test failed')
    if r.rep['end_speed']>.005 or abs(r.rep['torso_deg'][-1]-180.)>6.:
        raise RuntimeError('Did not finish the turn and stop')
    if report['entry']['simultaneous_over_5N_s']['right_left']<.35:
        raise RuntimeError('Two-hand support too short')
    if geometry:
        minimum=min([v[0] for v in report['self_gaps_mm']]+[14.])
        if minimum<case['clearance_threshold_mm'] or any(row['stl_contact_fraction']<1. for row in report['loaded_stl_pairs'].values()):
            raise RuntimeError('Self-clearance or original mesh check failed')
    if r.rep['sphere_mm'][0]<case['target_distance_mm']:raise RuntimeError('Insufficient progress')
    if 'minimum_approach_mm' in case:
        entry=report['entry']['approach']
        if entry['displacement_mm'][0]<case['minimum_approach_mm']:
            raise RuntimeError('Insufficient progress before the turn')
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case',nargs='?',default='dualstart')
    parser.add_argument('--fast',action='store_true',help='omit mesh and separation probes')
    args=parser.parse_args()
    reproduce_dual(args.case,geometry=not args.fast)
