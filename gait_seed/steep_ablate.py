"""One-change controls for the upper-grade lateral-aim intervention."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from steep import designs,trial,OUT

def cases():
    p=designs('aim18')[1]
    g=designs('waist17')[1]
    return {
        'position_only_no_bias':replace(p,lateral_aim_d=0.,bias_steer=0.),
        'position_17':replace(g,lateral_aim=.55),
        'both_17':replace(g,lateral_aim=.55,lateral_aim_d=.10),
        'same_18_controller_grade17':replace(p,grade=17.),
        'no_lead':replace(p,lateral_aim=0.,lateral_aim_d=0.),
        'position_only':replace(p,lateral_aim_d=0.),
        'velocity_only':replace(p,lateral_aim=0.),
        'no_double_palm_bias':replace(p,bias_steer=0.),
        'constant_arm94':replace(p,arm_ratio=.94),
        'zero_lift_goal':replace(p,lift=0.),
        'no_high_yaw_mix':replace(p,yaw_mix=0.),
        'lower_force_floor':replace(p,low_force=32.,force_N=32.),
        'zero_high_foot_diagonal':replace(p,diagonal=.85)}

def summarize(item):
    tag,settings,result=item
    return dict(tag=tag,settings=settings,metrics=result)

def run(tag,workers=1,keys=None):
    path=OUT/(tag+'.jsonl')
    options=cases()
    keys=keys or list(options)
    jobs=[(tag+'_'+key,options[key],False,None,True,1) for key in keys]
    with path.open('x',encoding='utf8') as f,ProcessPoolExecutor(workers) as pool:
        for item in pool.map(trial,jobs):
            f.write(json.dumps(summarize(item))+'\n');f.flush()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag')
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--cases',nargs='+',choices=list(cases()))
    a=p.parse_args();run(a.tag,a.workers,a.cases)
