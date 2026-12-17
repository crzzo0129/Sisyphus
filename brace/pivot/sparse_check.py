"""Verify sparse estimate parity, constant-offset cancellation and motion screens."""
from sparse_load import *
from sparse_runtime import SparseStartup
from phase_response import PhaseMap
from phase_sweep import held_out

def parity(source='obs40',maps_file='phase_map.npz'):
    with np.load(OUT/(source+'.npz')) as f:
        tests=f['series'];labels=f['tests']
    maps=PhaseMap.load(OUT/maps_file)
    rng=np.random.default_rng(6477)
    jitter=rng.normal(0.,1.e-4,tests.shape)
    bias=rng.normal(0.,5.e-4,(len(tests),1,29))
    truth=labels[:,0]+4.7*labels[:,1]
    result=[]
    for count in (1,2):
        selected,coefficients=calibrate(source,count)
        key=OUT/('sparse_'+str(count)+'.npz')
        np.savez_compressed(key,reference=selected.reference,kernel=selected.kernel,
             coef=selected.coef,direction=selected.direction,indices=selected.indices)
        live=SparseStartup.load(key)
        def estimate(windows):
            loads=[]
            for x in windows:
                live.observe(None,0)
                for i,row in enumerate(x[:,live.indices],1):live.observe(row,i)
                loads.append(live.load)
            return np.asarray(loads)
        correct=estimate(tests)
        base=np.stack([selected.predict(x) for x in tests])
        missing=np.full_like(tests,np.nan)
        missing[:,:,live.indices]=tests[:,:,live.indices]
        if not np.array_equal(base,np.stack([selected.predict(x) for x in missing])):
            raise RuntimeError('Unexpected response to other channels')
        diff=np.max(abs(correct[:,None]*live.direction-base))
        biased=estimate(tests+bias)
        noisy=estimate(tests+jitter)
        output=[]
        for j in (0,3,21,35,50):
            window=np.vstack([selected.reference[0],tests[j][:,live.indices]])
            stream=np.stack([live.compensation(window[min(i,32)],i,maps) for i in range(3475)])
            batch=maps.changes(base[j])
            output.append(np.max(abs(stream-batch)))
        r=dict(count=count,calibration=coefficients,direction=selected.direction,
               estimate_discrepancy=diff,maximum_target_error=max(output),
               fixed_bias_change=np.max(abs(correct-biased)),noiseless_mae=np.mean(abs(correct-truth)),
               independent_noise_mae=np.mean(abs(noisy-truth)),noiseless_max=np.max(abs(correct-truth)))
        if max(r['estimate_discrepancy'],r['maximum_target_error'],r['fixed_bias_change'])>1e-10:
            raise RuntimeError('Parity or constant bias failure')
        print(count,{k:v for k,v in r.items() if k not in ('calibration','direction')},flush=True)
        result.append(r)
    dump(OUT/'sparse_parity.json',result)
    return result
if __name__=='__main__':
    diagnostic()
    parity()
    if '--motion' in sys.argv:
        from run_phase import prepare
        system,maps=prepare()
        for count in (1,2):run_sparse(system,maps,'phase_test_sparse'+str(count),held_out(),count=count)
