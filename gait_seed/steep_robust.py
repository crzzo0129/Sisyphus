"""Physical model perturbations with an unchanged nominal steep controller."""
from dataclasses import replace,asdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco as mj
import json,argparse
from steep import build,Extension,OUT
from terrain import make_ramp,contact_labels

def tests(label):
    if label=='load':
        return [dict(mass=x) for x in [29.,31.]]+[dict(rolling=x) for x in [.013,.017]]+[
            dict(mu_sole=x) for x in [.8,.9]]+[dict(mu_palm=x) for x in [.25,.31]]
    if label=='timing':
        return [dict(stride=s) for s in (2,3,4,5)]+[dict(dt=.001,stride=s) for s in (2,4)]
    if label=='geometry':
        return [dict(chords=n) for n in (12,20,24,32)]
    if label=='compound':
        return [dict(mass=29.,rolling=.013,mu_palm=.31,mu_sole=.9),
                dict(mass=31.,rolling=.017,mu_palm=.25,mu_sole=.8)]
    raise KeyError(label)

def simulate(job):
    source,tag,change=job
    saved=json.loads((OUT/(source+'.json')).read_text())
    ext=Extension(**saved['extension'])
    if 'chords' in change:ext=replace(ext,chords=change['chords'])
    runner=build(ext)
    nominal=asdict(runner.scene)
    actual=replace(runner.scene,**{k:v for k,v in change.items() if k in nominal})
    if actual!=runner.scene:
        physical=make_ramp(actual,runner.surface,tile9=runner.plan.tile9)
        m0=runner.m
        assert np.array_equal(m0.opt.gravity,physical.opt.gravity)
        assert [m0.geom(i).name for i in range(m0.ngeom)]==[physical.geom(i).name for i in range(physical.ngeom)]
        prev=runner.d
        runner.scene=actual;runner.m=physical
        runner.d=mj.MjData(physical)
        runner.d.qpos[:]=prev.qpos;runner.d.qvel[:]=prev.qvel;runner.d.ctrl[:]=prev.ctrl
        mj.mj_forward(physical,runner.d)
        runner.labels=contact_labels(physical,runner.surface)
    assert asdict(runner.nominal)==nominal
    stride=change.get('stride',1)
    s=runner.run(stride=stride)
    meta=runner.save(tag,s,stride)
    r=meta['results'].copy()
    torque=runner.m.actuator_gainprm[:,0]*(s['ctrl']-s['qpos'][:,7:36])
    limit=runner.m.jnt_actfrcrange[1:30,1]
    r['command_ratio_max']=float((np.abs(torque)/limit).max())
    r['complete']=bool(runner.d.time>=runner.ref.end-actual.dt)
    r['end_speed']=float(abs(s['qvel'][-round(.5/actual.dt):,35]).max())
    r['stronger_min_N']=float(s['pad_N'].sum(axis=2).max(axis=1).min())
    r['foot_min_N']=float(s['sole_metrics'][:,:,0].sum(axis=1).min())
    r['foot_max_N']=float(s['sole_metrics'][:,:,0].sum(axis=1).max())
    r['success']=bool(r['complete'] and r['delta_x_m']>=6. and r['max_abs_y_m']<.1
                      and r['rollback_x_m']<.02 and r['limit_margin_rad']>=0.
                      and r['max_extra_N']<1.e-5 and r['end_speed']<.01 and r['gap_fraction']==0.)
    r['continuous']=bool(r['success'] and min(r['foot_min_N'],r['stronger_min_N'])>=10.)
    res=dict(source=source,tag=tag,change=change,nominal=nominal,actual=asdict(actual),metrics=r)
    (OUT/(tag+'_test.json')).write_text(json.dumps(res,indent=2),encoding='utf8')
    return res

def run(source,series,name,workers=1,indices=None):
    jobs=[(source,f'{name}_{i:02d}',c) for i,c in enumerate(tests(series)) if indices is None or i in indices]
    if not jobs:raise ValueError('No trials selected.')
    path=OUT/(name+'.jsonl')
    with path.open('x',encoding='utf8') as f,ProcessPoolExecutor(workers) as pool:
        for res in pool.map(simulate,jobs):
            f.write(json.dumps(res)+'\n');f.flush()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source');p.add_argument('series');p.add_argument('tag')
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--indices',type=int,nargs='+')
    a=p.parse_args();run(a.source,a.series,a.tag,a.workers,a.indices)
