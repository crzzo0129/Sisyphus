"""Locate initial air gaps versus actual mid-course relapses on a paired set."""
from .screen import actor_for,evaluate
from .model import Scene,build
from .task import Task,make_task
from .validate import physical_setup
from .engine import Single
import argparse,json,csv
import torch
import mujoco as mj
import numpy as np
from dataclasses import replace
from pathlib import Path

@torch.inference_mode()
def run(model,dataset,out,reserve=None):
    saved,net=actor_for(model)
    r=json.loads(dataset.with_suffix('.json').read_text())
    rows=[z for z in csv.DictReader(dataset.with_suffix('.csv').open()) if z['branch']=='0']
    assert len(rows)==len(r['cases'])
    start=r.get('start','jitter')
    if reserve is None:reserve=r.get('reserve',saved['task'].get('reserve',0.))
    sc=replace(Scene(**saved['scene']),dt=.002,collision='shell',sole_tau=.006,ball_tau=.016)
    m=build(sc)
    task=replace(Task(**saved['task']),branch=0,reserve=reserve)
    eng=Single(m,.002,True)
    env=make_task(eng,sc,task)
    env.reset_all(True)
    q0=eng.d.qpos.copy()
    v0=eng.d.qvel.copy()
    # Position contacts are geometry tests. Check them at t=0 before the
    # controller can affect either state. Then re-run the short failed starts.
    results=[]
    for x,row in zip(r['cases'],rows):
        assert int(row['case'])==x['case']
        dq,dv=physical_setup(2,x['seed'],start=start)
        eng.d.qpos[:]=q0+dq[1];eng.d.qvel[:]=v0+dv[1]
        mj.mj_fwdPosition(m,eng.d)
        def contact(names,others):
            ids={m.geom(k).id for k in names}
            return any(c.dist<=0 and ((c.geom1 in ids and c.geom2 in others) or
                (c.geom2 in ids and c.geom1 in others)) for c in eng.d.contact)
        feet=contact(['left_foot','right_foot'],{j for j in range(m.ngeom) if
                     m.geom(j).name=='floor' or m.geom(j).name.startswith('grade_')})
        palms=contact([side+'_pad_'+str(i) for side in ('left','right') for i in range(9)],{m.geom('stone').id})
        info=dict(case=x['case'],feet_at_reset=feet,palms_at_reset=palms,strict=row['strict'],
                after_catch=row['after_catch'],foot_gap_first_ms=None,foot_gap_last_ms=None,
                push_gap_first_ms=None,push_gap_last_ms=None,first_catch_ms=row['first_catch_ms'])
        if row['after_catch']!='True':
            pert=replace(sc,slope=x['slope'],mass=x['mass'])
            act=Single(build(pert),.002,True)
            task_instance=make_task(act,pert,task)
            task_instance.reset_all(True)
            act.d.qpos[:]+=dq[1];act.d.qvel[:]+=dv[1]
            fs=[]
            for _ in range(10):
                task_instance.step(net(task_instance.observe()),reset=False)
                fs.append(act.gauge.force[0].numpy().copy())
            f=np.concatenate(fs)
            if np.min(f[:,22:24].sum(1))>=10 and np.min(f[int(float(row['first_catch_ms'])/2):,:18].sum(1)+f[int(float(row['first_catch_ms'])/2):,19])>=10:
                # The first 200 ms do not explain this failure. Inspect every substep.
                full=[]
                def collect(m,s,p,q,v,f,tau):full.append(f)
                result=evaluate((model,x['slope'],x['mass'],0,x['seed'],2,1,1.,5.8,.10,.03,.03,False,None,reserve,start),inspect=collect)
                assert result['after_catch']==(row['after_catch']=='True')
                f=full[0]
            for key,F in [('foot',f[:,22:24].sum(1)),('push',f[:,:18].sum(1)+f[:,19])]:
                ix=np.flatnonzero(F<10.)
                if key=='push':ix=ix[ix>=int(float(row['first_catch_ms'])/2)]
                if len(ix):
                    info[key+'_gap_first_ms']=int(2*ix.min())
                    info[key+'_gap_last_ms']=int(2*ix.max())
        results.append(info)
    with out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(info))
        w.writeheader();w.writerows(results)
    print(len(rows),*(sum(z[k] for z in results) for k in ('feet_at_reset','palms_at_reset')))
    for z in results:
        if z['after_catch']!='True':print(*z.values())
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('dataset',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    run(**vars(args))
