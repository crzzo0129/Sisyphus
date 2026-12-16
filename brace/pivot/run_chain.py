"""One physical episode: pivot feet under palm load, transfer to chest, shoulder and back."""
from run_steps import *
from chain_report import chain_report

def load_case(name):
    return json.loads((BASE/'cases'/(name+'.json')).read_text(encoding='utf8'))

def make_policy(case):
    task=Task(**case['task'])
    stages=load_case(case['prefix'])['stages']+case['stages']
    controls=[prepare_one(task,stage) for stage in stages]
    servos=[Servo(**s['landing']) for s in stages]
    policy=join(controls)
    # A scene parameter at rest, before the first integration step.
    q,v=policy.x0
    q=q.copy()
    q[37]=case['initial_ball_y_m']
    assert not np.any(v)
    policy.x0=q,v
    return policy,servos

def verify(name,rec,expected,geometry=True):
    a=certify(name,geometry=geometry)
    if geometry:a['loaded_stl_pairs']=check(name)
    a['support']=summarize(name)
    a['transfer']=chain_report(name)
    a['digest_match']={k:a['sha256'][k]==v for k,v in expected.items()}
    dump(OUT/(name+'_verified.json'),a)
    print('Exact trajectory digests:',a['digest_match'])
    if a['external'] or a['replay_max_q_err']>1e-9 or a['replay_max_v_err']>1e-8 or a['replay_max_force_err']>1e-6:
        raise RuntimeError('Independent replay mismatch or external load')
    if rec.rep['steps']!=rec.rep['target'] or rec.rep['low_load_fraction']>0. or rec.rep['other_impulses_Ns']:
        raise RuntimeError('Motion or continuous load failed')
    if a['transfer']['unplanned_ball_impulse_Ns'] or a['support']['range_margin']<0.:
        raise RuntimeError('Unexpected ball contact or range violation')
    if geometry and (any(row[0]<0 for row in a['self_gaps_mm']) or any(v['stl_contact_fraction']<1. for v in a['loaded_stl_pairs'].values())):
        raise RuntimeError('Check shell approximation or inter-link clearance')
    if not all(a['digest_match'].values()):print('Check solver versions and asset differences.')
    return a

def run(name='series',geometry=True,control=False):
    case=load_case(name)
    policy,servos=make_policy(case)
    out='run_'+name
    rec=policy.trial(servos,out)
    verification=verify(out,rec,case['reference_sha256'],geometry)
    if control:
        q,v=policy.x0
        q=q.copy()
        q[37]=0.
        policy.x0=q,v
        base=policy.trial(servos,out+'_centered')
        print('Centered control, minimum and maximum normal force',base.rep['force'][::2])
    return rec,verification

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fast',action='store_true',help='omit mesh and clearance probes')
    p.add_argument('--centered-control',action='store_true',help='also execute a second episode with initial y=0')
    args=p.parse_args()
    run(geometry=not args.fast,control=args.centered_control)
