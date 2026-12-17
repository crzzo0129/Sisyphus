"""Prefix identity at and after the predeclared comparison interval."""
from relay_full import get,OUT
from grade_archive import packed
import numpy as np
import argparse,json

def test(tag,failed,accepted):
    path=OUT/(tag+'.json')
    if path.exists():raise FileExistsError(path)
    a,b=[get(n) for n in (failed,accepted)]
    assert a['reason']!='complete' and b['reason']=='complete'
    assert a['palms_only'] and b['palms_only']
    assert (OUT/(failed+'_scene.xml')).read_bytes()==(OUT/(accepted+'_scene.xml')).read_bytes()
    assert all(a[k]==b[k] for k in ('scene','hill','relay','support','offsets','climb_support','lateral','gains'))
    assert all(a['sustain'][k]==b['sustain'][k] for k in a['sustain'])
    u,v=[np.load(OUT/(n+'.npz')) for n in (failed,accepted)]
    dt=a['scene']['dt'];n0,n1=round(38.78/dt),round(44.10/dt)
    n=len(u['t'])
    assert np.array_equal(u['t'],v['t'][:n]) and n>n1
    for name,x in [(failed,u),(accepted,v)]:
        audit=get(name,'_audit')
        assert audit['checks']['actual_replay'] and audit['checks']['no_external_support']
        assert packed(x['qpos'])==audit['qpos_sha256']==get(name)['qhash']
    assert get(accepted,'_validated')['passed']
    keys=('qpos','qvel','ctrl','tau','pad_N','sole_metrics','chest_N','w_foot','w_hand',
          'moment_cost','heel_toe_gap_m','pad_delta','sole_cap_N')
    prefix={}
    for key in keys:
        x=u[key];y=v[key][:n]
        idx=np.flatnonzero((x!=y).reshape(n,-1).any(axis=1))
        steps=int(idx[0]) if len(idx) else n
        assert steps>=n1 and packed(x[:steps])==packed(y[:steps])
        prefix[key]=dict(shared_samples=steps,first_change_s=float(steps*dt) if steps<n else None,
                         prefix_hash=packed(x[:steps]),fixed_hash=packed(x[n0:n1]))
    assert prefix['ctrl']['shared_samples']<n
    data=dict(failed=failed,accepted=accepted,qhash=[a['qhash'],b['qhash']],prefix=prefix,
        checks_until_s=n1*dt,fixed_samples=n1-n0,failed_s=n*dt,failed_reason=a['reason'],
        notes=['A single-face push can still fail the subsequent exit. The predeclared seven cycles are identical between the two runs.',
               'A null first_change_s indicates agreement over the entire shorter recording.'])
    path.write_text(json.dumps(data,indent=2),encoding='utf8')
    print(failed,accepted,'first changed command',prefix['ctrl']['first_change_s'],'failure',n*dt)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('failed');p.add_argument('accepted')
    test(**vars(p.parse_args()))
