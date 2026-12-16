"""Frozen-parameter tests and known-geometry sensitivity for the long-ramp controller."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from ramp import *

def tests(group):
    if group=='timing':
        return [dict(stride=i) for i in (2,3,4,5,10)]+[dict(dt=.001,stride=i) for i in (1,2,4)]
    if group=='geometry':
        return [dict(chords=i) for i in (12,16,32,48)]+[dict(length=l) for l in (2.6,4.0)]
    if group=='load':
        return [dict(mass=i) for i in (29.,31.)]+[dict(rolling=i) for i in (.013,.017)]+[
                dict(mu_sole=i) for i in (.8,.90)]+[dict(mu_palm=i) for i in (.25,.31)]+[
                dict(initial_y=i) for i in (-.005,.005)]
    if group=='grade':
        return [dict(final_deg=i) for i in (14.,14.5,15.5,16.,16.5,17.)]
    if group=='long':
        return [dict(cycles=i) for i in (48,60,75)]
    raise KeyError(group)

def task(job):
    base,tag,change=job
    original=json.loads((OUT/f'{base}.json').read_text(encoding='utf8'))
    cfg=Scene(**original['scene'])
    real=replace(cfg,**{k:v for k,v in change.items() if k in asdict(cfg)})
    grade=Grade(**original['grade'])
    grade=replace(grade,**{k:v for k,v in change.items() if k in asdict(grade)})
    plan=RampPlan(**original['plan'])
    plan=replace(plan,**{k:v for k,v in change.items() if k in asdict(plan)})
    test=Runner(plan,grade,real)
    # Use true contact and load coefficients only in the physical simulator.
    # The inverse model excludes the sphere from its joint-space dynamics;
    # sphere mass, rolling and contact coefficients are provided by nominal.
    for key in ('mass','rolling','mu_palm','mu_sole','mu_ball'):
        setattr(test.nominal,key,getattr(cfg,key))
    if 'initial_y' in change:
        test.d.qpos[[1,37]]+=change['initial_y']
        mj.mj_forward(test.m,test.d)
    stride=change.get('stride',1)
    s=test.run(stride=stride)
    full=test.save(tag,s,stride)
    r=full['results'].copy()
    r['complete']=bool(test.d.time>=test.ref.end-real.dt)
    r['success']=bool(r['complete'] and r['delta_x_m']>=6. and r['max_abs_y_m']<.1
                  and r['rollback_x_m']<.02 and r['limit_margin_rad']>=0.
                  and r['max_extra_N']<1.e-5 and r['end_speed']<.01 and r['gap_fraction']==0.)
    r['continuous_hand_load']=bool(r['success'] and r['unloaded_fraction']==0.)
    feet=s['sole_metrics'][:,:,0].sum(axis=1)
    r['foot_load_under_10_frames']=int(np.sum(feet<10.))
    result=dict(source=base,name=tag,change=change,
                setup='Geometry and time step known. Load, contact and initial offset modifications not provided to controller.',
                metrics=r)
    (OUT/f'{tag}_test.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    return result

def run_case(base,name,group,workers=3):
    path=OUT/(name+'.jsonl')
    if path.exists():raise FileExistsError(path)
    jobs=[(base,f'{name}_{i:02d}',d) for i,d in enumerate(tests(group))]
    with path.open('w',encoding='utf8') as f,ProcessPoolExecutor(workers) as pool:
        for result in pool.map(task,jobs):
            f.write(json.dumps(result)+'\n');f.flush()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base');p.add_argument('name')
    p.add_argument('--group',choices=['timing','geometry','load','grade','long'],required=True)
    p.add_argument('--workers',type=int,default=3)
    a=p.parse_args();run_case(a.base,a.name,a.group,a.workers)
