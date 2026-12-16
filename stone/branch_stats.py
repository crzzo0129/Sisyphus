"""Paired counterfactual analysis. Bootstrap over cases, never physics steps."""
from pathlib import Path
import numpy as np
import json,csv,argparse,hashlib,math

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def wilson(k,n):
    z=1.959963984540054
    p=k/n
    mid=p+z*z/(2*n)
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return dict(n=n,success=k,frac=p,ci95=[max(0.,(mid-half)/(1+z*z/n)),min(1.,(mid+half)/(1+z*z/n))])

def sign_test(k,m):
    n=k+m
    if not n:return 1.
    return min(1.,sum(math.comb(n,i) for i in range(min(k,m)+1))*2./2**n)

def contingency(x,y):
    both=int(sum(p and q for p,q in zip(x,y)))
    a=sum(x)-both
    b=sum(y)-both
    return dict(both=both,first_only=a,second_only=b,neither=len(x)-both-a-b,
                mcnemar_two_sided=sign_test(a,b))

def effect(a,b,key,rng,nboot):
    # Changes are first (chest) relative to second (hand) on the same successes.
    x,y=(np.array([float(o[key]) for o in trial]) for trial in (a,b))
    assert np.all(y>0.)
    relative=100.*(x/y-1.)
    idx=rng.integers(len(a),size=(nboot,len(a)))
    L=int(sum(x<y));G=int(sum(x>y))
    return dict(n=len(a),lower=L,higher=G,tie=len(a)-L-G,first_mean=float(x.mean()),second_mean=float(y.mean()),
                mean_difference=float((x-y).mean()),ratio_of_means_pc=float(100.*(x.mean()/y.mean()-1.)),
                mean_paired_change_pc=float(relative.mean()),median_change_pc=float(np.median(relative)),
                paired_ci95_pc=np.percentile(relative[idx].mean(1),[2.5,97.5]).tolist(),
                sign_two_sided=sign_test(L,G))

def read(path):
    meta=json.loads(path.with_suffix('.json').read_text())
    rows=list(csv.DictReader(path.with_suffix('.csv').open()))
    data={k:{} for k in (0,1,-1)}
    for row in rows:
        i=int(row['case']);k=int(row['branch'])
        assert i not in data[k]
        x=meta['cases'][i]
        assert int(row['seed'])==x['seed'] and float(row['slope'])==x['slope'] and float(row['mass'])==x['mass']
        data[k][i]=row
    N=meta['n']
    assert all(sorted(data[k])==list(range(N)) for k in (0,1))
    c,h=[[data[k][i] for i in range(N)] for k in (0,1)]
    g=[]
    for i,(a,b) in enumerate(zip(c,h)):
        s=a['shoulder_rms_fraction']
        assert s==b['shoulder_rms_fraction']
        expect=b if s and float(s)<.5 else a
        g.append(expect)
        if i in data[-1]:
            obs=data[-1][i]
            assert all(obs[k]==expect[k] for k in expect if k not in ('branch','selected'))
    return dict(chest=c,hand=h,gate=g),dict(sha256=sha(path.with_suffix('.csv')),
              policy=meta['sha256'],seed=meta['seed'],reserve=meta.get('reserve'),start=meta.get('start','jitter'),
              direct_checks=len(data[-1]),n=N,gate_chest=sum(x['branch']=='0' for x in g))

def score(src,nboot=10000,seed=91873,ref=None):
    rng=np.random.default_rng(seed)
    data,info=read(src)
    out=dict(source=info,bootstrap_seed=seed,bootstrap_n=nboot,score={},paired={},changes={})
    def metric(o,k):
        if k=='strict_unclipped':return o['strict']=='True' and o['unclipped']=='True'
        return o[k]=='True'
    keys=('ok','strict','strict_unclipped','after_catch','unclipped')
    for name,records in data.items():
        out['score'][name]={k:wilson(sum(metric(row,k) for row in records),len(records)) for k in keys}
        out['score'][name]['initial_gap_n']=sum(float(row['first_catch_ms'] or 'inf')>0. for row in records)
        out['score'][name]['force_relapse_n']=sum(float(row['longest_relapse_ms'] or 0.)>0. for row in records)
        out['score'][name]['support_loss_n']=sum(float(row['min_feet_N'])<10. for row in records)
        out['score'][name]['sat_n']=sum(float(row['sat_ms'])>0. for row in records)
    for k in keys:
        out['paired'][k]=contingency(*[[metric(x,k) for x in data[j]] for j in ('chest','hand')])
    for mode in ('all','chest','hand'):
        subset=[i for i,(x,y,g) in enumerate(zip(*data.values()))
                if x['after_catch']==y['after_catch']=='True' and
                (mode=='all' or data[mode][i] is g)]
        if not subset:continue
        ch,ha=([data[j][i] for i in subset] for j in ('chest','hand'))
        names=['positive_J','shoulder_integral','shoulder_peak_Nm','sole_slide_mps','palm_slide_mps','x']
        out['changes'][mode]={k:effect(ch,ha,k,rng,nboot) for k in names}
        out['changes'][mode]['work_per_forward_m']=effect(
            *[[dict(eff=float(x['positive_J'])/float(x['x'])) for x in j] for j in (ch,ha)],'eff',rng,nboot)
    if ref:
        d,m=read(ref)
        for k in ['n','seed','policy','start']:assert info[k]==m[k]
        out['reference']=m
        out['against_reference']={}
        for j in data:
            assert all(all(x[k]==y[k] for k in ('case','seed','slope','mass')) for x,y in zip(data[j],d[j]))
            out['against_reference'][j]={k:contingency([metric(x,k) for x in data[j]],
                                                         [metric(y,k) for y in d[j]]) for k in keys}
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src',type=Path)
    p.add_argument('--ref',type=Path)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    o=score(a.src,ref=a.ref)
    target=a.out or a.src.with_suffix('.stats.json')
    target.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
    print(target,o['source'],o['score']['gate']['unclipped'])
    for k,v in o['changes'].items():
        for key in ('shoulder_integral','positive_J','work_per_forward_m'):
            e=v[key]
            print(k,e['n'],e['lower'],key,round(e['mean_paired_change_pc'],4),np.round(e['paired_ci95_pc'],3))
