"""Offline decision sensitivity of the crest stop rule to scalar measurement noise.

This checks whether the selected gait cycle would change, not whether the robot
would still complete a physical episode. Only positions at or before the
one-time decision are used. Independent Gaussian noise is a diagnostic.
"""
from adaptive_stop import *
import warnings

def decisions(X,t,cfg,period=.76,stride=1):
    delta=cfg.sampling*stride
    W=np.zeros_like(X)
    W[:,stride:]=(X[:,stride:]-X[:,:-stride])/delta
    mask=(X>cfg.warmup)&(W>cfg.floor_velocity)
    rate=np.log(np.maximum(W[:,:-stride],1.e-12)/np.maximum(W[:,stride:],1.e-12))/delta
    valid=mask[:,:-stride]&mask[:,stride:]&(rate>0.)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        beta=np.nanpercentile(np.where(valid,rate,np.nan),cfg.percentile,axis=1)
    phase=np.rint((t[-1]-period*np.arange(cfg.mean_cycles,-1,-1)-t[0])/cfg.sampling).astype(int)
    dx=np.median(np.diff(X[:,phase],axis=1),axis=1)
    speed=np.median(W[:,phase[1:]],axis=1)
    enough=(valid.sum(axis=1)>=cfg.min_samples)&(beta>cfg.gain_floor)&(dx>.035)&(speed>cfg.floor_velocity)
    total=cfg.observe_cycle+(cfg.station-X[:,-1]-speed/np.maximum(beta,1.e-9))/np.maximum(dx,1.e-9)
    count=np.where(enough,np.clip(np.rint(total),cfg.first,cfg.limit),cfg.first)
    return count.astype(int),beta,enough

def analyze(tag,n=256,seed=76121):
    meta=json.loads((OUT/(tag+'.json')).read_text(encoding='utf8'))
    r=meta['adaptive'];choice=r['choice'];cfg=Target(**r['target'])
    if choice is None or not cfg.position_only or cfg.fixed:raise ValueError('Expected a closed-loop position-only decision.')
    raw=np.load(OUT/(tag+'_observed.npz'))['t_x_v']
    # Include the full flat observation period, plus guard samples at its start.
    raw=raw[raw[:,0]>=56.]
    t,x,_=raw.T
    assert t[-1]==choice['time_s']
    target=choice['final_cycles'];base=choice['estimated_rate_s_inv']
    count,beta,enough=decisions(x[None],t,cfg)
    if count[0]!=target or abs(beta[0]-base)>1.e-7:raise ValueError('No-noise mismatch.')
    rng=np.random.default_rng(seed)
    error=rng.standard_normal((n,len(x)))
    results=[]
    for mm in [0.,.002,.005,.010,.025,.050,.1,.25,.5,1.,2.]:
        noisy=x[None]+error*(mm*.001)
        for stride in (1,2,3,4,5):
            counts,b,ok=decisions(noisy,t,cfg,stride=stride)
            results.append(dict(noise_sd_mm=mm,difference_ms=round(1000*cfg.sampling*stride),
                fraction_same_cycle=float((counts==target).mean()),fraction_with_estimate=float(ok.mean()),
                rate_q05_med_q95_s_inv=[float(v) for v in np.nanpercentile(b,[5.,50.,95.])],
                mean_abs_rate_error_s_inv=float(np.nanmean(abs(b-base))),
                mean_abs_cycle_change=float(abs(counts-target).mean())))
    report=dict(trace=tag,qhash=meta['qhash'],n=n,seed=seed,requested=cfg.station,baseline_cycle=target,
                baseline_rate=base,results=results,
                detail='Position noise in the endpoint observer only. 20 ms is the live controller. Larger time differences are offline alternatives. Changes of selected cycle measure decision sensitivity only.')
    (OUT/(tag+'_sensitivity.json')).write_text(json.dumps(report,indent=2),encoding='utf8')
    print(tag,target,base,[(r['noise_sd_mm'],round(r['fraction_same_cycle'],3))
             for r in results if r['difference_ms']==20])
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('names',nargs='+')
    p.add_argument('--samples',type=int,default=256);p.add_argument('--seed',type=int,default=76121)
    a=p.parse_args()
    for tag in a.names:analyze(tag,a.samples,a.seed)
