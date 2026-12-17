"""Validate joint-only sensor stress, same physical starts and matched noise."""
from score_extended import HERE,check,read
from collections import Counter
from statistics import mean
import argparse,json,math,hashlib,struct

def summary(d):
    results={}
    for mode,rows in d.items():
        error=[[est-val for est,val in zip(x['estimated'],x['offsets'],strict=True)] for x in rows]
        mae=[mean(abs(e[i]) for e in error) for i in range(3)]
        valid=[x for x in rows if x['success']]
        results[mode]=dict(passed=len(valid),also6mm=sum(x['clearance_mm_20ms']>=6 for x in valid),
            complete=sum(x['duration_s']==69.5 for x in rows),mae=mae,
            load_mae=mean(abs(e[0]+4.7*e[1]) for e in error),
            failures=dict(Counter(k for x in rows for k in x['failures'])))
    for src,dst in [('original','centered'),('clean','centered')]:
        v=Counter((x['success'],y['success']) for x,y in zip(d[src],d[dst],strict=True))
        results[src+'_to_'+dst]=dict(gained=v[False,True],lost=v[True,False],neither=v[False,False],both=v[True,True])
    return results

def verify(folder):
    d={mode:read(folder/('bias_'+mode+'.json')) for mode in ('clean','original','centered')}
    starts=set()
    for i,(c,o,z) in enumerate(zip(*d.values(),strict=True)):
        starts.add(tuple(c['offsets']))
        for k,x in zip(d,(c,o,z),strict=True):
            if x['observer']!=k:raise ValueError('Wrong observer')
            check(x,'extension')
            if x['offsets']!=c['offsets'] or x['clean_sha256']!=c['clean_sha256']:
                raise ValueError('Different physical startup data')
            for key in ('clean_sha256','corrupted_sha256'):
                if len(bytes.fromhex(x[key]))!=32:raise ValueError('Invalid window digest')
            if not math.isfinite(x['error_rms_mrad']):raise ValueError('Invalid noise scale')
        if c['error_rms_mrad']!=0. or c['clean_sha256']!=c['corrupted_sha256']:raise ValueError('Corrupted reference')
        if c['estimated']!=o['clean_estimate'] or c['estimated']!=c['clean_estimate']:raise ValueError('Changed calibration')
        if o['error_rms_mrad']<=0. or o['error_rms_mrad']!=z['error_rms_mrad']:raise ValueError('Incorrect noise level')
        if o['corrupted_sha256']!=z['corrupted_sha256']:raise ValueError('Unpaired noise')
        if i>=12 and min(c['offsets'][:2])<0.:raise ValueError('Wrong stratum')
    if len(starts)!=24 or len(d['clean'])!=24:raise ValueError('Missing or repeated case')
    digest=hashlib.sha256(b''.join(struct.pack('<3d',*x['offsets']) for x in d['clean'])).hexdigest()
    if digest!='0dbf400fc6bb3ff3a330d3903e9e1a8775ee65d4bf69f4daf46b78fc8440f686':
        raise ValueError('Wrong stratification or case order')
    tests=read(folder/'bias_check.json')
    if max(tests['centered']['max_change_fixed_bias'])>=1e-11:raise ValueError('Uncancelled constant offset')
    return dict(conditions_sha256=digest,all=summary(d),
       mixed=summary({k:r[:12] for k,r in d.items()}),
       heavier=summary({k:r[12:] for k,r in d.items()}))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',default='cases')
    report=verify(HERE/parser.parse_args().folder)
    print(json.dumps(report,indent=2))
