"""Continuous hold-out set for the 12-to-16 degree branch experiment.

The 0.50 gate is fixed before evaluating the shared randomized cases.
Forking is unnecessary. Two forced rollouts must give exactly the same
pre-choice load. We check the true gated policy in extra simulation runs.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
from .screen import evaluate
from pathlib import Path
import numpy as np
import csv,hashlib,json,argparse
from concurrent.futures import ProcessPoolExecutor

def design(n=128,seed=8152261):
    rng=np.random.default_rng(seed)
    return [dict(case=i,slope=rng.uniform(11.,13.),mass=rng.uniform(26.,34.),seed=int(rng.integers(1,2**31-1)))
            for i in range(n)]

def run(item):
    name,x,audit,legs,power,reserve,start=item
    pair=[]
    for branch in [0,1,-1] if audit else [0,1]:
        r=evaluate((name,x['slope'],x['mass'],branch,x['seed'],2,1,1.,5.8,.10,.03,.03,legs,power,reserve,start))
        r['case']=x['case']
        r['unclipped']=bool(r['after_catch'] and not r['sat_ms'])
        pair.append(r)
    value=pair[0]['shoulder_rms_fraction']
    assert pair[1]['shoulder_rms_fraction']==value
    if audit:
        expected=pair[int(value is not None and value<.5)]
        for k in expected:
            if k not in ('branch','selected'):
                assert expected[k]==pair[2][k],(k,expected[k],pair[2][k])
        if value is not None:assert expected['selected']==pair[2]['selected']
    return pair

def main():
    p=argparse.ArgumentParser()
    p.add_argument('model',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--n',type=int,default=128)
    p.add_argument('--seed',type=int,default=8152261)
    p.add_argument('--audit-every',type=int,default=8)
    p.add_argument('--leg-odometry',action='store_true')
    p.add_argument('--reserve',type=float)
    p.add_argument('--lateral-power',type=int,choices=range(5))
    p.add_argument('--start',choices=('jitter','planted','pose'),default='jitter')
    a=p.parse_args()
    a.out.parent.mkdir(exist_ok=True,parents=True)
    cases=design(a.n,a.seed)
    params=dict(n=a.n,seed=a.seed,cases=cases,audit=a.audit_every,odometry=a.leg_odometry,
                power=a.lateral_power,reserve=a.reserve,model=a.model.name,
                sha256=hashlib.sha256(a.model.read_bytes()).hexdigest())
    if a.start!='jitter':params['start']=a.start
    if a.reserve is None:params.pop('reserve')
    j=a.out.with_suffix('.json')
    if j.is_file():assert json.loads(j.read_text())==params
    else:j.write_text(json.dumps(params,indent=1))
    f=a.out.with_suffix('.csv')
    old=[]
    if f.exists():
        with f.open(newline='') as stream:old=list(csv.DictReader(stream))
    done=0
    for z in range(a.n):
        expected=[0,1,-1] if a.audit_every and z%a.audit_every==0 else [0,1]
        if [int(r['branch']) for r in old if int(r['case'])==z]!=expected:break
        done+=1
    if done==len(cases):return
    old=[r for r in old if int(r['case'])<done]
    items=[(str(a.model),x,bool(a.audit_every and x['case']%a.audit_every==0),a.leg_odometry,a.lateral_power,a.reserve,a.start)
           for x in cases[done:]]
    print('Native paired evaluation',a.out.name,a.n,done,flush=True)
    with ProcessPoolExecutor(max_workers=a.threads) as pool,f.open('w',newline='') as stream:
        writer=None
        for i,pair in enumerate(pool.map(run,items)):
            if writer is None:
                writer=csv.DictWriter(stream,fieldnames=list(pair[0]))
                writer.writeheader()
                writer.writerows(old)
            writer.writerows(pair)
            stream.flush()
            if not (i+done+1)%8 or i+done+1==a.n:print('cases',i+done+1,flush=True)
if __name__=='__main__':main()
