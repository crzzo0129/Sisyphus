"""Single physical rollouts for an angled chest start or a palm-supported approach."""
from run_loaded import *
from step_report import segments

def steep_controller(case):
    t=Task(**case['task'])
    controllers=[]
    for stage in case['stages']:
        mo=Motion(**stage['motion'])
        mode=stage['mode']
        if mode=='rotation':
            gen=lambda p,task,motion:shell_curve(p,task,motion,**stage['projection'])
            a=StepControl(t,stage['knots'],mo,gen=gen).fit()
        elif mode=='exchange':
            a=StepControl(t,stage['knots'],mo).fit()
        elif mode in ('palm','walk'):
            nodes=stage['ref']
            tm,q,u=(np.asarray(nodes[key]) for key in ['t','q','u'])
            if mode=='walk':
                a=control_from_nodes(t,tm,q,u,mo)
            else:
                gen=lambda p,task,motion:curves(tm,q,u,motion,task)
                a=StepControl(t,None,mo,gen=gen).fit()
        else:
            raise ValueError(mode)
        controllers.append(a)
    s=join(controllers)
    pos,vel=s.x0
    if np.any(vel):raise ValueError('Starting velocities must be zero')
    q=pos.copy()
    q[37]=case['initial_ball_y_m']
    s.x0=q,vel
    for index,time,width,j,delta in case['target_adjustments']:
        start=s.cuts[index-1]*s.step if index else 0.
        s.u[:,j:j+len(delta)]+=pulse(s.tim-start,time,width)[:,None]*np.asarray(delta)
    return s,[Servo(**case['landing'])]*len(controllers)

def torso_contacts(rec):
    ids=lambda labels:[rec.s.names.index(name) for name in labels]
    groups={'chest':['chest_pad'],'shoulder':['right_shoulder_roll_link','right_shoulder_yaw_link'],'back':['back_guard']}
    P={key:rec.pressure[:rec.k,ids(labels)].sum(axis=1) for key,labels in groups.items()}
    overlay={}
    for a,b in [('chest','shoulder'),('shoulder','back')]:
        both=(P[a]>5.)&(P[b]>5.)
        overlay[a+'_'+b]=float(np.count_nonzero(both)*rec.dt)
    loads=rec.foot[:rec.k,:,2]
    info=dict(overlap_s=overlay,
        intervals_over_5N={k:[[rec.t[i],rec.t[j]] for i,j in segments(p>5.)] for k,p in P.items()},
        minimum_support_N=loads.sum(axis=1).min(),
        under_1N_ms=(loads<1.).sum(axis=0)*rec.dt*1e3,
        max_under_1N_ms=[longest(loads[:,i]<1.)*rec.dt*1e3 for i in range(2)])
    return info

def reproduce_steep(key='side14',geometry=True):
    case=load_case(key)
    name='run_'+key
    s,servo=steep_controller(case)
    r=s.trial(servo,name)
    report=certify(name,geometry=geometry)
    report['support']=summarize(name)
    report['torso_contacts']=torso_contacts(r)
    print('Contact transfer',report['torso_contacts'])
    roles=[stage['mode'] for stage in case['stages']]
    turn_end=s.cuts[roles.index('rotation')]*s.step
    if 'palm' in roles:
        report['transfer']=transfer_report(name,s.cuts[0]*s.step,turn_end)
    if 'walk' in roles:
        report['back_segment']=back_report(name,start=turn_end)
    if geometry:report['loaded_stl_pairs']=check(name)
    report['digest_match']={k:report['sha256'][k]==v for k,v in case['reference_sha256'].items()}
    print('Exact trajectory digests:',report['digest_match'])
    dump(OUT/(name+'_verified.json'),report)
    if report['external'] or report['replay_max_q_err']>1e-9 or report['replay_max_v_err']>1e-8 or report['replay_max_force_err']>1e-6:
        raise RuntimeError('External load or inconsistent replay')
    if r.rep['steps']!=r.rep['target'] or r.rep['low_load_fraction']>0. or r.rep['other_impulses_Ns']:
        raise RuntimeError('Incomplete motion, contact loss or extra impulse')
    permitted={'chest_pad','back_guard','right_shoulder_roll_link','right_shoulder_yaw_link'}
    if 'palm' in roles:permitted.update('left_pad_'+str(i) for i in range(9))
    if set(r.rep['impulses_Ns'])-permitted:
        raise RuntimeError('Unplanned load path')
    if r.rep['tau_ratio']>1.00001 or r.rep['min_joint_margin']<0. or report['torso_contacts']['minimum_support_N']<20.:
        raise RuntimeError('Torque, joint or support test failed')
    if r.rep['end_speed']>.005 or abs(r.rep['torso_deg'][-1]-180.)>6.:
        raise RuntimeError('Did not finish the turn and stop')
    if geometry:
        minimum=min([v[0] for v in report['self_gaps_mm']]+[14.])
        if minimum<case['clearance_threshold_mm'] or any(row['stl_contact_fraction']<1. for row in report['loaded_stl_pairs'].values()):
            raise RuntimeError('Self-clearance or original mesh check failed')
    if 'target_distance_mm' in case and r.rep['sphere_mm'][0]<case['target_distance_mm']:
        raise RuntimeError('Insufficient progress')
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('case',nargs='?',default='side14')
    parser.add_argument('--fast',action='store_true',help='omit mesh and separation probes')
    args=parser.parse_args()
    reproduce_steep(args.case,geometry=not args.fast)
