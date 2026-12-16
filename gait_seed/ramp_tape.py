"""Counterfactual playback under the same perturbations as ramp_robust.

The low-level position servos, damping and torque bounds stay active. Only the
outer WBC state feedback is removed, by playing the nominal command recording
in the perturbed simulator. The nominal case must reproduce before evaluation.
"""
import argparse,json,hashlib
from dataclasses import replace
import numpy as np
import mujoco as mj
from ramp_review import OUT,model_for
from terrain import make_ramp,contact_labels
from walk import contact_metrics

def run(source,base,change,save=None):
    m0,cfg,surface,meta=model_for(source)
    sc=replace(cfg,**{k:v for k,v in change.items() if hasattr(cfg,k)})
    m=make_ramp(sc,surface,tile9=meta['plan']['tile9']) if change else m0
    d=mj.MjData(m)
    d.qpos[:]=base['qpos'][0]
    d.qvel[:]=base['qvel'][0]
    d.ctrl[:]=base['qpos'][0,7:36]
    d.qpos[[1,37]]+=change.get('initial_y',0.)
    mj.mj_forward(m,d)
    stride=round(meta['step_s']/cfg.dt)
    labels=contact_labels(m,surface)
    q,v,t=base['qpos'],base['qvel'],base['t']
    Q=np.empty_like(q);V=np.empty_like(v)
    extra=np.empty(len(q));pads=np.zeros((len(q),2,9))
    feet=np.zeros((len(q),2,2))
    sites=[m.site(side+'_'+kind).id for kind in ('sole','palm') for side in ('left','right')]
    contacts=[]
    for i in range(len(q)):
        Q[i]=d.qpos;V[i]=d.qvel
        if i%stride==0:
            mj.mj_forward(m,d)
            d.ctrl[:]=base['ctrl'][i]
        mj.mj_forward(m,d)
        *_,bad=contact_metrics(m,d,pads[i],labels,sites,feet[i])
        extra[i]=sum(x[1] for x in bad)
        if extra[i]>1.e-5 and not contacts:contacts=[(k,float(f)) for k,f in bad]
        mj.mj_step(m,d)
        # The lower-plane axis check is sufficient in the launch region.
        if np.min(surface.gap(d.qpos[None,:3],0.))<.47 or abs(d.qpos[1])>.28 or not np.all(np.isfinite(d.qpos)):break
    n=i+1;Q=Q[:n];V=V[:n];extra=extra[:n]
    x=Q[:,36];y=Q[:,37]
    forward=float(d.qpos[36]-x[0]);lateral=float(np.max(np.abs(y)))
    rollback=float(np.max(np.maximum.accumulate(x)-x))
    limits=m.jnt_range[1:30]
    marker=np.minimum(Q[:,7:36]-limits[:,0],limits[:,1]-Q[:,7:36])
    end_speed=float(np.max(np.abs(V[-round(.5/cfg.dt):,35])))
    gaps=surface.gap(Q[:,36:39],cfg.R)
    N=pads[:n].sum(axis=2)
    weak=N.max(axis=1)<10.
    result=dict(change=change,duration_s=float(d.time),complete=bool(n==len(q)),forward_m=forward,
                rollback_m=rollback,lateral_m=lateral,extra_peak_N=float(extra.max()),
                first_extra=contacts,limit_margin_rad=float(marker.min()),min_foot_total_N=float(feet[:n,:,0].sum(axis=1).min()),
                hand_sub10_frames=int(np.sum(weak)),max_ground_gap_m=float(gaps.max()),end_speed_mps=end_speed,
                first_weak_hand_time_s=float(t[np.flatnonzero(weak)[0]]) if np.any(weak) else None,
                first_extra_time_s=float(t[np.flatnonzero(extra>1.e-5)[0]]) if np.any(extra>1.e-5) else None,
                qhash=hashlib.sha256(Q.tobytes()).hexdigest())
    result['success']=bool(n==len(q) and forward>=6. and lateral<.1 and rollback<.02 and marker.min()>=0.
                           and extra.max()<1.e-5 and end_speed<.01 and gaps.max()<0.)
    if not change and (result['qhash']!=meta['qhash'] or not np.array_equal(V,v)):
        raise ValueError('Unmodified playback failed nominal reproduction.')
    if save is not None:
        path=OUT/(save+'.npz')
        if path.exists():raise FileExistsError(path)
        np.savez_compressed(path,t=t[:n],qpos=Q,qvel=V,ctrl=base['ctrl'][:n],bad=extra,pad_N=pads[:n],
                            sole_metrics=feet[:n],source=source,meta=json.dumps(result))
    return result

def compare(source,disturbances,name):
    path=OUT/(name+'.jsonl')
    if path.exists():raise FileExistsError(path)
    base=dict(np.load(OUT/(source+'.npz')))
    ref=run(source,base,{})
    if not ref['success']:raise ValueError(ref)
    tests=[json.loads(x) for x in (OUT/(disturbances+'.jsonl')).read_text().splitlines()]
    with path.open('x',encoding='utf8') as f:
        for j,test in enumerate(tests):
            if test['source']!=source:raise ValueError(test['source'])
            tag=f'{name}_{j:02d}'
            openpd=run(source,base,test['change'],tag)
            result=dict(tag=tag,change=test['change'],outer_feedback=test['metrics'],recorded_pd=openpd,
                        source=source,reference_sha256=ref['qhash'])
            f.write(json.dumps(result)+'\n');f.flush()
            print(tag,test['change'],openpd['success'],round(openpd['duration_s'],3),round(openpd['forward_m'],3),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source');p.add_argument('disturbances');p.add_argument('name')
    a=p.parse_args()
    compare(a.source,a.disturbances,a.name)
