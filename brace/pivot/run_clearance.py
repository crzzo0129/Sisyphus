"""Two reproducible shoulder-target changes on the same fixed physical model."""
from run_exit import *
from margin import adjust
import copy

def configured():
    extension=load_case('ascent')
    prefix=load_case(extension['base'])
    case=dict(prefix,walk=prefix['walk']+extension['walk'])
    return exit_policy(case)

def prepared(key='clearance',state=None):
    if state is None:state=configured()
    controller,servos,cut=state
    controller=copy.copy(controller)
    controller.u=controller.u.copy()
    controller.d=mj.MjData(controller.m)
    spec=load_case('margins')[key]
    adjust(controller,**spec['adjust'])
    return controller,servos,cut

def evaluate_clearance(key='clearance',geometry=True,state=None):
    spec=load_case('margins')[key]
    policy,servos,cut=prepared(key,state)
    name='run_'+key
    r=policy.trial(servos,name)
    a=verify(name,r,spec['reference_sha256'],geometry)
    a['back_segment']=back_report(name,start=cut*policy.step)
    dump(OUT/(name+'_verified.json'),a)
    if geometry:
        values=a['self_gaps_mm']
        whole=min(v[0] for v in values)
        right=min(v[0] for v in values if 'right_palm' in v and any('right_hip' in str(s) for s in v))
        print('Whole-body and right hand-to-hip clearances (mm)',whole,right)
        if right<6. or (key=='clearance' and whole<6.):
            raise RuntimeError('Insufficient clearance')
    if a['back_segment']['distance_mm']<3000. or a['back_segment']['end_speed_mm_s']>5.:
        raise RuntimeError('Insufficient progress or incomplete stop')
    return r,a

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cases',nargs='*',default=['clearance'])
    p.add_argument('--fast',action='store_true')
    args=p.parse_args()
    state=configured()
    for key in args.cases:evaluate_clearance(key,not args.fast,state)
