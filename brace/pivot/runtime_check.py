"""Runtime parity and sensitivity of a 32-tick proprioceptive estimator."""
from scene import *
from load_observer import JointObserver
from online_load import StartupLoad
from load_response import Response
from types import SimpleNamespace

def assess(path='obs40',source='response40'):
    with np.load(OUT/(path+'.npz')) as z:
        ref=z['reference'];ex=z['examples'];labels=z['labels'];Y=z['tests'];test=z['series']
    with np.load(OUT/(source+'.npz')) as f:
        force=f['force'];balance=f['balance']
    n=force.shape[1]
    sim=SimpleNamespace(u=np.zeros((n,29)),tim=np.arange(n)*.02)
    response=Response(sim,force,balance)
    result=[]
    for centered in [False,True]:
        live=StartupLoad.fit(ref,ex,labels,centered=centered)
        obs=JointObserver(ref,live.weights)
        y=np.stack([obs.predict(x) for x in test])
        e=abs(y-Y)
        rng=np.random.default_rng(3534)
        bias=rng.normal(0.,.0005,(len(test),1,29))
        jitter=rng.normal(0.,.0001,test.shape)
        with_bias=np.stack([obs.predict(x) for x in test+bias])
        with_noise=np.stack([obs.predict(x) for x in test+jitter])
        error=[]
        for j in [0,3,6,10,21,35]:
            angles=np.vstack([ref[0],test[j]])
            online=[live.compensation(angles[min(i,32)],i,force,balance) for i in range(n)]
            offline=response.commands(y[j])
            error.append(abs(online-offline).max())
        res=dict(centered=centered,overall_mae=e.mean(axis=0),max_abs=e.max(axis=0),
            bias_mae=abs(with_bias-Y).mean(axis=0),bias_shift=abs(with_bias-y).max(axis=0),
            iid_mae=abs(with_noise-Y).mean(axis=0),max_command_error=max(error),noise=obs.noise_gains())
        print(res,flush=True)
        if res['max_command_error']>1e-12:raise RuntimeError('Runtime target mismatch')
        live.dump(OUT/(path+('_centered' if centered else '_lean')+'.npz'))
        result.append(res)
    dump(OUT/(path+'_runtime.json'),result)
if __name__=='__main__':assess()
