"""Compare interventions over a single common planned horizon before the crest."""
from relay_full import OUT,get
import argparse,numpy as np,json,hashlib
from relay_verify import open_case

def collect(label,tag,deadline):
    m,s,sc,meta,x=open_case(tag)
    t=x['t'];sel=t<deadline
    q=x['qpos'][sel];f=x['sole_metrics'][sel,:,0];h=x['pad_N'][sel].sum(axis=(1,2))+x['chest_N'][sel]
    joint=q[:,7:36]
    margin=np.minimum(joint-m.jnt_range[1:30,0],m.jnt_range[1:30,1]-joint)
    pair=f.sum(axis=1);i=int(pair.argmax())
    err=np.abs(x['tau'][sel]/m.jnt_actfrcrange[1:30,1])
    windows={}
    for name,a,b in [('approach',0.,15.48),('lean',15.48,19.5),('brace',19.5,25.2),('return',25.2,deadline)]:
        ids=np.flatnonzero((t[sel]>=a)&(t[sel]<b))
        if not len(ids):continue
        windows[name]=dict(frames=len(ids),peak_N=float(pair[ids].max()),min_N=float(pair[ids].min()),
             weak_body_frames=int(np.count_nonzero(h[ids]<10.)),min_joint_rad=float(margin[ids].min()))
    return dict(label=label,tag=tag,qhash=meta['qhash'],observed_s=float(t[sel][-1]+sc.dt),
        coverage=float(np.sum(sel)*sc.dt/deadline),complete_window=bool(len(q)==round(deadline/sc.dt)),
        pair_max_N=float(pair[i]),peak_time_s=float(t[i]),pair_min_N=float(pair.min()),
        above700_frames=int(np.count_nonzero(pair>700.)),body_min_N=float(h.min()),
        weak_body_frames=int(np.count_nonzero(h<10.)),weak_support_frames=int(np.count_nonzero(pair<10.)),
        minimum_joint_rad=float(margin.min()),worst_joint=m.joint(int(margin.min(axis=0).argmin()+1)).name,
        knee_min_rad=float(q[:,[10,16]].min()),peak_torque_fraction=float(err.max()),max_unplanned_N=float(np.max(x['bad'][sel])),
        windows=windows,model_digest=hashlib.sha256((OUT/(tag+'_scene.xml')).read_bytes()).hexdigest())

def compare(name,full,control,screens=None):
    screens=screens or full
    tags={'all_components':full,'no_moment_regularization':screens+'_moment',
        'no_stance_force_bound':screens+'_force','no_extra_ankle_margin':screens+'_ankle','reference':control}
    lead=get(full);start=np.load(OUT/(full+'.npz'))
    assert get(full,'_validated')['passed'] and get(control,'_validated')['passed']
    rows={}
    observed=30.5
    if screens!=full:
        earlier=np.load(OUT/(screens+'.npz'))
        if not np.array_equal(start['ctrl'][:15250],earlier['ctrl'][:15250]):observed=29.78
        length=round(observed/.002)
        for key in ['qpos','qvel','ctrl','tau','sole_metrics','pad_N','chest_N']:
            assert np.array_equal(start[key][:length],earlier[key][:length]),key
    for key,tag in tags.items():
        md=get(tag)
        for label in ('scene','crossing','hill','gravity','finish','recovery'):
            assert md[label]==lead[label],label
        # The platform observer chooses the stop counter after this window.
        # In truncated runs it retains its initial value of 91.
        for g0,g1 in zip(md['gait'],lead['gait']):
            assert all(g0[k]==g1[k] for k in g0 if k!='stop_cycle')
            assert min(g0['stop_cycle'],g1['stop_cycle'])*2.*g0['step_t']>observed
        for field in ('qpos','qvel'):
            assert np.array_equal(np.load(OUT/(tag+'.npz'))[field][0],start[field][0])
        if key in ('reference','no_extra_ankle_margin'):assert md['relay']==get(control)['relay']
        else:assert md['relay']==lead['relay']
        rows[key]=collect(key,tag,observed)
    assert len({row['model_digest'] for row in rows.values()})==1
    result=dict(horizon_s=observed,rows=rows,source_of_ablation=screens,
        notes='All rows are from complete feedback starts clipped to the stated horizon. '
        'The three ablation rows are control-development screens only. Only the first and last policies '
        'also underwent whole-episode validation. Inspect measured contact and joint margins together.')
    out=OUT/(name+'.json')
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(result,indent=2),encoding='utf8')
    for key,row in rows.items():print(key,*[round(row[k],4) for k in ['observed_s','pair_max_N','above700_frames','pair_min_N','body_min_N','minimum_joint_rad']])
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('full');p.add_argument('control')
    p.add_argument('--screens')
    a=p.parse_args();compare(a.name,a.full,a.control,a.screens)
