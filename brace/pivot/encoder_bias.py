"""Observer-only bias and jitter challenge with matched full-state tracking."""
from phase_sweep import *
from extended_response import ExtendedTargets
from online_load import StartupLoad
import argparse,hashlib

BIAS=.50
JITTER=.10
RIDGE=.1

def fresh_cases():
    # Two preassigned strata. The first varies all signs. The second increases
    # both mass and slope, keeping the other disturbances in the same range.
    rng=np.random.default_rng(62333)
    result=[]
    for base,width in (([-.9,-.19,-3.5],[1.8,.38,7.]),([.35,.11,-3.5],[.65,.08,7.])):
        n=12
        strips=np.stack([rng.permutation(n) for _ in range(3)],axis=1)
        u=(strips+rng.uniform(size=strips.shape))/n
        result.extend(np.array(base)+np.array(width)*u)
    return np.array(result)

def offset_noise(index):
    # Constant per encoder over the 640 ms window, plus white temporal noise.
    rng=np.random.default_rng(32699+index)
    return (rng.normal(0.,BIAS,(1,29))+rng.normal(0.,JITTER,(32,29)))*.001

def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()

def centered():
    # Project out one constant angle per encoder before the same ridge fit.
    with np.load(OUT/'obs40.npz') as z:
        model=StartupLoad.fit(z['reference'],z['examples'],z['labels'],ridge=RIDGE,centered=True)
    k=model.weights
    if np.max(abs(k.reshape(32,29,3).sum(axis=0)))>1e-12:raise ValueError('Residual constant sensitivity')
    return JointObserver(model.reference,k)

class PerturbedEstimate:
    def __init__(self,sensor,policy,index,mode):
        self.sensor=sensor
        self.policy=policy
        self.noise=offset_noise(index)
        if mode=='clean':self.noise*=0.
        self.mode=mode
    def __call__(self,x):
        y=x+self.noise
        live=StartupLoad(self.sensor.reference,self.sensor.K)
        for q in y:live.observe(q)
        est=self.sensor.predict(y)
        if not np.array_equal(est,live.estimate):raise RuntimeError('Streaming estimator disagreement')
        self.info=dict(estimated=est,clean_sha256=sha(x),corrupted_sha256=sha(y),
              clean_estimate=self.sensor.predict(x),error_rms_mrad=1e3*np.sqrt(np.mean(self.noise**2)))
        return self.policy.commands(est)

def diagnostic(sensor,tag='bias_check'):
    center=centered()
    with np.load(OUT/'obs40.npz') as z:tests=z['tests'];series=z['series']
    results={}
    case_noise=np.stack([offset_noise(i+100) for i in range(len(tests))])
    fixed=np.random.default_rng(20128).normal(0.,.5e-3,(len(tests),1,29))
    for mode,observer in [('original',sensor),('centered',center)]:
        predict=lambda x:np.stack([observer.predict(row) for row in x])
        pred=predict(series);noisy=predict(series+case_noise)
        changed=predict(series+fixed)
        def metrics(y):
            err=y-tests
            load=err[:,0]+4.7*err[:,1]
            return dict(mae=abs(err).mean(axis=0),rmse=np.sqrt(np.mean(err**2,axis=0)),
                  load_mae=abs(load).mean(),load_q95=np.quantile(abs(load),.95))
        result=dict(clean=metrics(pred),biased=metrics(noisy),
                    max_change_fixed_bias=np.max(abs(changed-pred),axis=0),
                    noise_gains=observer.noise_gains())
        if mode=='centered' and max(result['max_change_fixed_bias'])>1e-11:raise ValueError('Offset residual')
        results[mode]=result
        print(mode,result,flush=True)
    dump(OUT/(tag+'.json'),results)

def sweep(system,maps,mode,points=None,tag='bias'):
    if points is None:points=fresh_cases()
    base,sv,sensor,_=setup_variant(system,'phase',maps)
    if mode=='centered':sensor=centered()
    elif mode not in ('clean','original'):raise ValueError(mode)
    policy=ExtendedTargets(base.u,base.K,maps)
    out=[]
    for i,point in enumerate(points):
        dm,ds,dy=point
        test=varied(base,dm,ds)
        extra=PerturbedEstimate(sensor,policy,i,mode)
        r=screen(test,sv,transverse_mm=dy,observer=extra,check_surface=True)
        r.update(offsets=point,adaptive=True,full=True,params=['extension'],observer=mode,**extra.info)
        out.append(r)
        print(i,mode,np.round(point,3),'estimated',np.round(r['estimated'],4),'t',r['duration_s'],'issues',r['failures'],flush=True)
        dump(OUT/(tag+'_'+mode+'.json'),out)
    return out

def main():
    from run_phase import prepare
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('modes',nargs='*',default=['diagnostic','clean','original','centered'])
    args=parser.parse_args()
    if any(k not in ('diagnostic','clean','original','centered') for k in args.modes):parser.error('Wrong mode')
    system,maps=prepare()
    for mode in args.modes:
        if mode=='diagnostic':diagnostic(system[2])
        else:sweep(system,maps,mode)
if __name__=='__main__':main()
