"""Offline noise study for a scalar center observer with optional touch events.

This never integrates a new robot trajectory. It measures decision consistency
on prefixes ending at the decision time. A binary touch observation marks
whether either palm was carrying any load during a 20 ms sample interval.
"""
from adaptive_stop import *
from stop_sensitivity import decisions

def free_spans(mask,length):
    edges=np.diff(np.r_[0,mask.astype(int),0])
    return [(int(a),int(b+1)) for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)) if b-a>=length]

def fit_rates(X,dt,spans,grid=None):
    if not spans:return np.full(len(X),np.nan)
    if grid is None:grid=np.arange(.02,1.501,.005)
    scores=np.zeros((len(X),len(grid)))
    for a,b in spans:
        t=np.arange(b-a)*dt
        shape=-np.expm1(-np.outer(t,grid))
        shape-=shape.mean(axis=0,keepdims=True)
        shape/=np.linalg.norm(shape,axis=0,keepdims=True)
        window=X[:,a:b]
        coefficient=(window-window.mean(axis=1,keepdims=True))@shape
        scores+=np.maximum(coefficient,0.)**2
    return grid[np.argmax(scores,axis=1)]

def recovered_cycles(X,beta,target):
    stride=round(.76/target.sampling)
    endpoints=X[:,-1-target.mean_cycles*stride::stride]
    average_speed=np.median(np.diff(endpoints,axis=1),axis=1)/.76
    # Use a robust period displacement as the speed scale, avoiding
    # differentiation of noisy positions in the phase estimate.
    total=target.observe_cycle+(target.station-X[:,-1]-average_speed/beta)/(.76*average_speed)
    return np.clip(np.rint(total),target.first,target.limit)

def entry(name,n=256,seed=21041):
    meta=json.loads((OUT/(name+'.json')).read_text(encoding='utf8'))
    p=meta['adaptive'];choice=p['choice'];cfg=Target(**p['target'])
    if not choice or cfg.fixed:raise ValueError('Need adaptive full outcome.')
    idx=choice['final_cycles'];base=choice['estimated_rate_s_inv']
    saved=np.load(OUT/(name+'_observed.npz'))['t_x_v']
    raw=np.load(OUT/(name+'.npz'))
    ticks=round(cfg.sampling/meta['scene']['dt']);first=round(56./cfg.sampling)
    t,X,_=saved[first:].T
    hand=raw['pad_N'].sum(axis=(1,2))
    cut=hand[first*ticks:(len(saved)-1)*ticks].reshape(-1,ticks)
    no_touch=np.max(cut,axis=1)<1.e-6
    spans=free_spans(no_touch&(X[:-1]>.1),round(.16/cfg.sampling))
    rng=np.random.default_rng(seed)
    error=rng.standard_normal((n,len(X)))
    items=[]
    for sigma in (0.,.01,.025,.05,.1,.25,.5,1.,2.,3.,5.):
        z=X+sigma*.001*error
        # Binary flags are left exact and only gate the intervals. The
        # underlying WBC never receives these diagnostic noisy positions.
        b=fit_rates(z,cfg.sampling,spans)
        out=recovered_cycles(z,b,cfg)
        row=dict(noise_mm=sigma,contact_bit_same=float(np.mean(out==idx)),
                 contact_bit_mae=float(np.mean(abs(b-base))),
                 contact_bit_beta=np.percentile(b,[5.,50.,95.]).tolist())
        for h in (1,5):
            c,bb,valid=decisions(z,t,cfg,stride=h)
            row[f'pos_{h*20}_same']=float(np.mean(c==idx))
            row[f'pos_{h*20}_mae']=float(np.nanmean(abs(bb-base)))
        items.append(row)
    answer=dict(name=name,n=n,seed=seed,qhash=meta['qhash'],expected=idx,clean_rate=base,
        samples=len(t),spans=[[float(t[i]),float(t[j-1])] for i,j in spans],results=items,
        detail='Offline choice only. The live estimator uses a 20 ms position difference. 100 ms and free-coast exponential fits are alternatives. Free intervals require one ideal latched touch bit per sample. Noise is independent in the endpoint observer only.')
    (OUT/(name+'_coast_noise.json')).write_text(json.dumps(answer,indent=2),encoding='utf8')
    print(name,len(spans),[(r['noise_mm'],round(r['contact_bit_same'],3),round(r['pos_100_same'],3)) for r in items])
    return answer

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('names',nargs='+')
    p.add_argument('--samples',type=int,default=256)
    a=p.parse_args()
    for name in a.names:entry(name,a.samples)
