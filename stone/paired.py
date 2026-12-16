"""Paired policy comparisons on untouched, continuous initial conditions."""
from pathlib import Path
import math,json,hashlib,csv,argparse
import numpy as np

def score(n,k):
    # 95% Wilson score interval for an individual rate under i.i.d. draws
    z=1.95996398454
    p=k/n
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return [(p+z*z/(2*n)+d*half)/(1+z*z/n) for d in (-1,1)]

def compare(x,y):
    # Candidate x against baseline y. Paired draws, not independent groups.
    win=int((x&~y).sum())
    loss=int((y&~x).sum())
    n=win+loss
    p=min(1.,2*sum(math.comb(n,i) for i in range(min(win,loss)+1))/(1<<n))
    return dict(win=win,loss=loss,both=int((x&y).sum()),neither=int((~x&~y).sum()),
                delta=float(x.mean()-y.mean()),exact_two_sided_McNemar=p)

def summarize(root,names):
    manifest=(root/'draws.json').read_text()
    plan=json.loads(manifest)
    n=plan['n']
    assert n==len(plan['draws'])
    result=dict(seed=plan['seed'],n=n,manifest_sha256=hashlib.sha256(manifest.encode()).hexdigest(),policies={},paired={})
    data={}
    for name in names:
        with (root/(name+'.csv')).open(newline='') as f:r=list(csv.DictReader(f))
        assert len(r)==n and len({x['case'] for x in r})==n
        for row,case in zip(r,plan['draws']):
            assert all(float(row[k])==v for k,v in case.items())
            assert (row['supported_unclipped']=='True')==((row['after_catch']=='True') and not float(row['sat_ms']))
        y=data[name]={}
        for k in ('ok','strict','after_catch','supported_unclipped'):
            assert {x[k] for x in r}<={'True','False'}
            y[k]=np.array([x[k]=='True' for x in r])
        y['no_clip']=np.array([float(x['sat_ms'])==0. for x in r])
        rec={k:dict(hits=int(v.sum()),wilson95=score(n,int(v.sum()))) for k,v in y.items()}
        rec['median_sat_ms']=float(np.median([float(x['sat_ms']) for x in r]))
        rec['sha256']=(root/(name+'.sha256')).read_text().strip()
        result['policies'][name]=rec
    base=data[names[0]]
    for name in names[1:]:
        result['paired'][name+' vs '+names[0]]={k:compare(x,base[k]) for k,x in data[name].items()}
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('names',nargs='+',help='baseline first')
    p.add_argument('--out',default='comparison.json')
    a=p.parse_args()
    summary=summarize(a.root,a.names)
    (a.root/a.out).write_text(json.dumps(summary,indent=2)+'\n')
    for name,c in summary['paired'].items():print(name,c['after_catch'],c['supported_unclipped'])
