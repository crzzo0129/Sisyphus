"""Hold-out test with paired continuous draws, distinct jitter per episode.

Draws must be generated before seeing any result. Every case runs the full
native physics examiner. The screen's strict and post-catch criteria both
remain available, and clipping is recorded separately.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
from .screen import evaluate
import numpy as np
import argparse,csv,json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

def sample(seed=5201296,n=128):
    rng=np.random.default_rng(seed)
    rows=[]
    for i in range(n):
        rows.append(dict(case=i,slope=float(rng.uniform(10.5,13.5)),mass=float(rng.uniform(26.,34.)),
                         seed=int(rng.integers(0,2**31-1))))
    assert len(set(x['seed'] for x in rows))==n
    return rows

def evaluate_draw(item):
    rec,filename,odom=item
    row=evaluate((filename,rec['slope'],rec['mass'],0,rec['seed'],2,1,1.,2.6,.10,.03,.03,odom))
    row['case']=rec['case']
    row['supported_unclipped']=bool(row['after_catch'] and not row['sat_ms'])
    return row

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    ap.add_argument('--policy',nargs='+',default=[])
    ap.add_argument('--kinematic',nargs='+',default=[])
    ap.add_argument('--n',type=int,default=128)
    ap.add_argument('--seed',type=int,default=5201296)
    ap.add_argument('--threads',type=int,default=2)
    a=ap.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    cases=sample(a.seed,a.n)
    manifest=json.dumps(dict(seed=a.seed,n=a.n,draws=cases),indent=2)
    registry=a.out/'draws.json'
    if registry.exists():
        if manifest!=registry.read_text():raise ValueError('Test set mismatch')
    else:registry.write_text(manifest)
    print('draws',len(cases),hashlib.sha256(manifest.encode()).hexdigest(),flush=True)
    for key in (False,True):
        for fn in a.kinematic if key else a.policy:
            name=Path(fn).stem+('_kinematic' if key else '')
            path=a.out/(name+'.csv')
            phash=hashlib.sha256(Path(fn).read_bytes()).hexdigest()
            record=a.out/(name+'.sha256')
            if record.exists() and record.read_text()!=phash:raise ValueError('Policy hash mismatch')
            record.write_text(phash)
            done=[]
            if path.exists():
                with path.open('r',newline='') as f:done=list(csv.DictReader(f))
                assert [int(r['case']) for r in done]==list(range(len(done)))
            print(name,phash,'complete',len(done),flush=True)
            if len(done)==len(cases):continue
            jobs=[(r,fn,key) for r in cases[len(done):]]
            with ProcessPoolExecutor(max_workers=a.threads) as pool,path.open('a',newline='') as f:
                writer=None
                for row in pool.map(evaluate_draw,jobs):
                    if not writer:
                        writer=csv.DictWriter(f,fieldnames=list(row))
                        if not done:writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                    done.append(row)
                    if len(done)%16==0 or len(done)==len(cases):
                        print(name,len(done),*[sum(str(r[k])=='True' for r in done)
                              for k in ['ok','strict','after_catch','supported_unclipped']],flush=True)
if __name__=='__main__':main()
