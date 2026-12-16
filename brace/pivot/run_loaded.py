"""Single-episode support exchange at 12 degrees with a 25 kg ball."""
from run_exit import *
from exit_control import curves
from loaded_shell import shell_curve
from margin import pulse
from loaded_report import transfer_report

def build_loaded(case,extensions=()):
    task=Task(**case['task'])
    commands=[]
    for stage in case['stages']:
        mode=stage['mode']
        mo=Motion(**stage['motion'])
        if mode=='palm':
            nodes=stage['ref']
            t,q,u=(np.array(nodes[key],float) for key in ('t','q','u'))
            gen=lambda p,plant,mot:curves(t,q,u,mot,plant)
            controller=StepControl(task,None,mo,gen=gen).fit()
        elif mode=='exchange':
            controller=StepControl(task,stage['knots'],mo).fit()
        elif mode=='rotation':
            controller=StepControl(task,stage['knots'],mo,gen=shell_curve).fit()
        else:
            raise ValueError(mode)
        commands.append(controller)
    split=sum(controller.N for controller in commands)
    for extra in extensions:
        for walk in extra['segments']:
            nodes=walk['ref']
            t,q,u=(np.array(nodes[key],float) for key in ('t','q','u'))
            commands.append(control_from_nodes(task,t,q,u,Motion(**walk['motion'])))
    control=join(commands)
    static,vel=control.x0
    static=static.copy()
    static[37]=case['initial_ball_y_m']
    if np.any(vel):raise ValueError('Initial conditions must be static')
    control.x0=static,vel
    for block in (case,*extensions):
        for stage,when,width,j,delta in block.get('target_adjustments',[]):
            t0=control.step*control.cuts[stage-1] if stage else 0.
            control.u[:,j:j+len(delta)]+=pulse(control.tim-t0,when,width)[:,None]*np.asarray(delta)
    no_servo=Servo(**case['landing'])
    return control,[no_servo]*len(commands),split

def run_loaded(variants=(),geometry=True):
    case=load_case('loadedturn')
    extra=[load_case(tag) for tag in variants]
    chosen=extra[-1] if extra else case
    name='run_'+(variants[-1] if variants else 'loadedturn')
    control,servos,split=build_loaded(case,extra)
    rec=control.trial(servos,name)
    result=certify(name,geometry=geometry)
    if geometry:result['loaded_stl_pairs']=check(name)
    result['support']=summarize(name)
    result['transfer']=transfer_report(name,step_stop=control.cuts[0]*control.step,turn_stop=split*control.step)
    target=chosen['reference_sha256']
    result['digest_match']={k:result['sha256'][k]==v for k,v in target.items()}
    print('Exact trajectory digests:',result['digest_match'])
    if extra:result['back_segment']=back_report(name,start=split*control.step)
    dump(OUT/(name+'_verified.json'),result)
    if result['external'] or result['replay_max_q_err']>1e-9 or result['replay_max_v_err']>1e-8 or result['replay_max_force_err']>1e-6:
        raise RuntimeError('Independent replay mismatch or external load')
    if rec.rep['steps']!=rec.rep['target'] or rec.rep['low_load_fraction']>0. or rec.rep['other_impulses_Ns']:
        raise RuntimeError('Motion or continuous load failed')
    if result['transfer']['unplanned_ball_impulse_Ns'] or result['support']['range_margin']<0. or rec.rep['tau_ratio']>1.00001:
        raise RuntimeError('Unexpected ball contact or range violation')
    if geometry:
        closest=min((row[0] for row in result['self_gaps_mm']),default=14.)
        print('Minimum non-adjacent clearance (mm)',closest)
        if closest<chosen['clearance_threshold_mm'] or any(m['stl_contact_fraction']<1. for m in result['loaded_stl_pairs'].values()):
            raise RuntimeError('Check loaded shell approximation or inter-link clearance')
    if np.min(np.sum(rec.foot[:rec.k,:,2],axis=1))<20. or result['transfer']['end_speed_mm_s']>5.:
        raise RuntimeError('Lost foot support or incomplete stop')
    if extra and result['back_segment']['distance_mm']<chosen['target_distance_mm']:
        raise RuntimeError('Insufficient progress')
    if not all(result['digest_match'].values()):print('Check solver versions and asset differences.')
    return rec,result

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('variants',nargs='*',help='optional walking extensions in order')
    parser.add_argument('--fast',action='store_true',help='omit mesh and separation probes')
    args=parser.parse_args()
    run_loaded(args.variants,geometry=not args.fast)
