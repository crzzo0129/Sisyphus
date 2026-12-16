"""From two pivot steps to two uphill steps in a single loaded episode."""
from run_chain import *
from exit_control import control_from_nodes
from back_report import back_report

def exit_policy(case):
    prefix=load_case(case['prefix'])
    stages=load_case(prefix['prefix'])['stages']+prefix['stages']
    task=Task(**prefix['task'])
    controllers=[prepare_one(task,s) for s in stages]
    servos=[Servo(**s['landing']) for s in stages]
    cut=sum(s.N for s in controllers)
    for segment in case['walk']:
        z=segment['ref']
        controller=control_from_nodes(task,np.array(z['t']),np.array(z['q']),np.array(z['u']),Motion(**segment['motion']))
        controllers.append(controller)
        servos.append(Servo(**segment['landing']))
    policy=join(controllers)
    q,v=policy.x0
    q=q.copy()
    q[37]=prefix['initial_ball_y_m']
    assert not np.any(v)
    policy.x0=q,v
    return policy,servos,cut

def experiment(case,name,geometry=True):
    policy,servos,cut=exit_policy(case)
    out='run_'+name
    rec=policy.trial(servos,out)
    result=verify(out,rec,case['reference_sha256'],geometry)
    result['back_segment']=back_report(out,start=cut*policy.step)
    dump(OUT/(out+'_verified.json'),result)
    report=result['back_segment']
    if report['distance_mm']<case['target_distance_mm'] or report['end_speed_mm_s']>5. or report['min_total_support_N']<20.:
        raise RuntimeError('Loaded exit progress, foot support or stop check failed')
    return rec,result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fast',action='store_true')
    args=p.parse_args()
    experiment(load_case('exit2'),'exit2',geometry=not args.fast)
