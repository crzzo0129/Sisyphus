"""Frozen shoulder gate vs both actions in matched, continuous terrain tests.

Every rollout starts from rest. Random numbers are generated once in the
parent. The two action choices never receive the sampled scene parameters.
"""
import argparse,csv,hashlib,json,math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .summit_trials import trial
from .push_metrics import endpoints
from .branch_stats import contingency


def cases(seed=581912,n=48):
    # Stratified interiors, separate from the integer grid. Within each group
    # balance the three factors marginally, without assigning meaning to order.
    rng=np.random.default_rng(seed)
    x=np.stack([(rng.permutation(n)+rng.random(n))/n for _ in range(3)],axis=1)
    return np.column_stack([28.+4.*x[:,0],14.+2.*x[:,1],.78+.07*x[:,2]])


def jobs(weights,groups,n,seed,threshold,reserve,verify):
    for i,(mass,resist,mu) in enumerate(cases(seed,n)):
        for group in groups:
            s=.85 if group!='friction' else mu
            hull=0 if group=='arc' else 192
            for branch in (0,1,-1) if i<verify else (0,1):
                yield group,i,(str(weights),float(mass),float(resist),0,reserve,0,
                                 branch,threshold,0.,0.,hull,float(s))


def run(item):
    group,i,args=item
    return dict(group=group,case=i,**trial(args))


def aggregate(rows,thr):
    d={}
    for row in rows:
        row.update(endpoints(row))
        i=int(row['case']);branch=int(row['branch'])
        dest=d.setdefault(i,{})
        assert branch not in dest
        dest[branch]=row
    ref=[];hand=[];gate=[]
    early=checks=0
    for i,z in sorted(d.items()):
        c,h=z[0],z[1]
        for k in ('mass','rolling_mm','shoe_mu','hull_facets','shoulder_rms','prefix_sha256'):
            assert c[k]==h[k],(i,k)
        assert c['checkpoint']==h['checkpoint']
        if not c['prefix_sha256']:
            early+=1
            assert c['checksum']==h['checksum']
            selected=c
        else:
            selected=h if float(c['shoulder_rms'])<thr else c
        if -1 in z:
            a=z[-1]
            assert a['checksum']==selected['checksum']
            assert int(a['selected'])==int(selected['branch'])
            assert all(a[k]==selected[k] for k in selected if k not in ('selected','branch'))
            checks+=1
        ref.append(c);hand.append(h);gate.append(selected)
    ok=tuple(int(r['task_ok']) for r in gate)
    common=np.array([a['task_ok'] and b['task_ok'] for a,b in zip(ref,hand)])
    score={}
    for name,runs in zip(('chest','hands','gate'),(ref,hand,gate)):
        outcomes=tuple(int(r['task_ok']) for r in runs)
        mean={k:float(np.mean([float(r[k]) for r,a in zip(runs,common) if a]))
                 for k in ('shoulder_total','work_J','shoulder_busy_s','sole_peak_N','mean_sole_slip')} if common.any() else {}
        score[name]=dict(route=sum(r['route_ok'] for r in runs),task=sum(outcomes),
              margin=sum(r['margin_ok'] for r in runs),strict=sum(str(r['passed'])=='True' for r in runs),
              gate_vs_method=contingency(ok,outcomes),common_means=mean)
    missing=[i for i,o in enumerate(ok) if not o]
    return dict(n=len(ref),early=early,checks=checks,gate_hands=sum(int(r['branch']) for r in gate),
        common=int(common.sum()),either=sum(a['task_ok'] or b['task_ok'] for a,b in zip(ref,hand)),
        gate_missed=missing,score=score)


def summarize(stem):
    meta=json.loads(stem.with_suffix('.json').read_text())
    rows=list(csv.DictReader(stem.with_suffix('.csv').open()))
    assert len(rows)==len(meta['cases'])
    out={}
    for g in meta['groups']:
        result=aggregate([r for r in rows if r['group']==g],meta['threshold'])
        assert result['n']==meta['n'] and result['checks']==meta['verify']
        out[g]=result
    dest=stem.with_suffix('.outcomes.json')
    data=dict(suites=out,threshold=meta['threshold'],n=meta['n'],weights=meta['sha256'],
              csv_sha=hashlib.sha256(stem.with_suffix('.csv').read_bytes()).hexdigest())
    dest.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(dest,[(k,r['gate_hands'],[x['task'] for x in r['score'].values()]) for k,r in out.items()])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('weights',type=Path,nargs='?')
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--seed',type=int,default=581912)
    p.add_argument('--threshold',type=float,default=.55)
    p.add_argument('--reserve',type=float,default=.025)
    p.add_argument('--n',type=int,default=48)
    p.add_argument('--verify',type=int,default=6)
    p.add_argument('--group',nargs='+',choices=['hull','arc','friction'],default=['hull','friction'])
    o=p.parse_args()
    if not o.weights:return summarize(o.out)
    if not 0<=o.verify<=o.n or len(set(o.group))!=len(o.group):p.error('Check groups, n and verify')
    todo=list(jobs(o.weights,o.group,o.n,o.seed,o.threshold,o.reserve,o.verify))
    o.out.parent.mkdir(exist_ok=True,parents=True)
    dest=o.out.with_suffix('.json')
    meta=dict(threshold=o.threshold,n=o.n,seed=o.seed,verify=o.verify,reserve=o.reserve,groups=o.group,
              sha256=hashlib.sha256(o.weights.read_bytes()).hexdigest(),cases=todo)
    if dest.exists():assert json.loads(dest.read_text())==json.loads(json.dumps(meta))
    else:dest.write_text(json.dumps(meta,indent=2)+'\n')
    with ProcessPoolExecutor(max_workers=o.threads) as pool,o.out.with_suffix('.csv').open('w',newline='') as f:
        for i,z in enumerate(pool.map(run,todo)):
            if i==0:
                writer=csv.DictWriter(f,fieldnames=list(z))
                writer.writeheader()
            writer.writerow(z);f.flush()
            print(i+1,len(todo),z['group'],z['case'],z['branch'],z['task_ok'],flush=True)
    summarize(o.out)

if __name__=='__main__':main()
