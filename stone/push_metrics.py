"""Separate a successful delivery from a continuous-load diagnostic.

Force is the sum of patch normal forces, an indicator of contact loading.
Zero load by itself never certifies a positive geometric separation.
"""
import numpy as np
from hashlib import sha256


def runs(mask):
    mask=np.asarray(mask,bool)
    return np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int))).reshape(-1,2)


def release_stats(force,grade_mask,progress,dt):
    """Measure every unloading between first engagement and the deck approach.

    Grade mask excludes the planned terminal release. Backward travel is
    measured over each interval plus its closing step, without interpolation.
    Durations are multiples of the stored physics step.
    """
    p=np.asarray(progress)
    force=np.asarray(force)
    grade_mask=np.asarray(grade_mask,bool)
    assert len(p)==len(force)+1 and grade_mask.shape==force.shape
    active=grade_mask & (force>=10.)
    lo=int(np.argmax(active)) if active.any() else len(force)
    valid=grade_mask.copy()
    valid[:lo]=False
    out={}
    for prefix,weak in [('weak',force<10.),('zero',force<=1.e-6)]:
        pairs=runs(valid & weak)
        length=pairs[:,1]-pairs[:,0]
        retreat=0.
        for a,b in pairs:
            z=p[a:b+1]
            retreat=max(retreat,float((np.maximum.accumulate(z)-z).max()))
        out.update({prefix+'_episodes':len(pairs),
                    prefix+'_total_ms':round(dt*1000.*length.sum(),4),
                    prefix+'_max_ms':round(dt*1000.*length.max(initial=0),4),
                    prefix+'_unrecovered':sum(int(b==len(force) or not valid[b] or weak[b]) for a,b in pairs),
                    prefix+'_rollback_m':retreat})
    return out


def endpoints(row):
    """Recompute identical outcome flags from either a CSV or a live run.

    Never read expected action class, measured hand duty or reward.
    """
    def num(k):return float(row[k])
    def yes(k):return str(row[k])=='True'
    route=bool(yes('stable') and num('lateral_m')<.10 and num('rollback_horizontal_m')<.020)
    intact=bool(route and num('min_joint_gap_rad')>0. and num('knee_min_rad')>.15
                and num('other_peak_N')<1.e-5 and yes('pass_normals')
                and num('ball_min_N')>10. and num('sole_min_N')>10.)
    return dict(route_ok=route,task_ok=intact,margin_ok=bool(intact and num('sat_ms')==0.))


def prefix_features(q,v,f,tau,decision,dec,dt):
    """Diagnostic features from the last two gait periods before a commitment.

    The prefix hash includes full state for *verification* only. Inputs
    below are past simulated actuator torques and foot contact measurements.
    """
    columns=['commit_s','prefix_sha256','slip_before','slide_p90','foot_p95','overlap_fraction',
             'shoulder_before','shoulder_p95','shoulder_change','shoulder_exposure',
             'knee_before','hip_before','arm_rms','foot_rms']
    out=dict.fromkeys(columns)
    if not decision:return out
    end=decision['tick']*dec
    samples=round(decision['window_s']/dt)
    if end<samples or end>len(f):raise ValueError('Invalid prefix')
    digest=sha256()
    for trace in (q[:end+1],v[:end+1],f[:end],tau[:end]):
        digest.update(trace.tobytes())
    h=slice(end-samples,end)
    F=f[h]
    T=tau[h]
    sole=F[:,22:24].sum(1)
    slip=F[:,24:26].sum(1)
    shoulder=abs(T[:,[15,16,17,22,23,24]]).max(1)
    n=len(T)//2
    values=[decision['seconds'],digest.hexdigest(),float(slip.sum()/max(1.,sole.sum())),
            float(np.quantile(slip/np.maximum(sole,1.),.9)),float(np.quantile(sole,.95)),
            float((F[:,22:24].min(1)>10.).mean()),decision['max_fraction'],
            float(np.quantile(shoulder,.95)),float(shoulder[n:].mean()-shoulder[:n].mean()),
            float((shoulder>=22.5).mean()),float(abs(T[:,[3,9]]).max()),float(abs(T[:,[0,6]]).max()),
            float(np.mean(T[:,15:]**2)**.5),float(np.mean(T[:,:12]**2)**.5)]
    return dict(zip(columns,values,strict=True))


if __name__=='__main__':
    r=release_stats(np.array([0,35,0,4,30,0,0]),[1,1,1,1,1,0,0],np.arange(8)*-.002,.002)
    assert r['weak_max_ms']==4 and r['zero_max_ms']==2 and r['zero_unrecovered']==0
    assert r['weak_episodes']==r['zero_episodes']==1
    assert abs(r['weak_rollback_m']-.004)<1.e-9
    r=release_stats([40,30,22,0,0],[1,1,1,1,1],np.arange(6),.002)
    assert r['weak_unrecovered']==r['zero_unrecovered']==1
    r=release_stats([45,45,70,55],[1,1,1,1],np.arange(5),.002)
    assert r['weak_episodes']==0 and r['zero_max_ms']==0
    print('OK: acquisition, unloading, recovery, terminal release.')
