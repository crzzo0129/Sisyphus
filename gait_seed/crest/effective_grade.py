"""Explain terrain-face overlaps with independently measured ground normals.

For each body sum normal force times the environment-to-body unit normal.
Convert the resultant to an angle in the world sagittal plane. Tangential
friction is deliberately excluded. The strict single-face test is retained.
"""
from tower_contact import open_case,get,OUT,dominance,runs,bounds,mj,np
import argparse,json

def measure(name):
    m,s,sc,meta,x=open_case(name)
    audit=get(name,'_audit')
    assert audit['qpos_sha256']==meta['qhash'] and audit['checks']['actual_replay']
    y=np.load(OUT/(name+'_audit.npz'))
    q,v,t,u=[x[k] for k in ('qpos','qvel','t','ctrl')]
    F=y['ground_N'];chest=y['chest_N'];dt=float(m.opt.timestep)
    high=(y['ball_station']>=s.lower.end)&(y['ball_station']<s.begin)
    idx=np.flatnonzero(high);last=int(idx[-1])+1;n=len(t)
    assert len(idx)>0 and s.g.top=='arc'
    eps=1.e-8
    names=list(s.faces);main=names.index('straight')
    geom={m.geom(k).id:j for j,k in enumerate(names)}
    ids=[m.geom(k).id for k in ('left_foot','right_foot','ball')];group={g:j for j,g in enumerate(ids)}
    force=np.zeros((n,3,len(names)))
    contact=np.zeros(force.shape,dtype=bool)
    vec=np.zeros((n,3,3));spot=np.full((n,2),np.nan)
    X=s.tangent;Z=-m.opt.gravity/np.linalg.norm(m.opt.gravity)
    axis=s.tangents[s.pre];start=s.origin(s.lower.end)
    d=mj.MjData(m);d.qpos[:]=q[0];d.qvel[:]=v[0];d.ctrl[:]=q[0,7:36];mj.mj_forward(m,d)
    cf=np.zeros(6);err=0.
    for i in range(last):
        err=max(err,float(np.max(np.abs(q[i]-d.qpos))),float(np.max(np.abs(v[i]-d.qvel))))
        mj.mj_forward(m,d);d.ctrl[:]=u[i];mj.mj_forward(m,d)
        if high[i]:
            spot[i]=s.lower.end+(d.geom_xpos[ids[:2]]-start)@axis
            for j,c in enumerate(d.contact):
                a,b=c.geom1,c.geom2
                if a in geom and b in group:k=group[b];f=geom[a];sign=1.
                elif b in geom and a in group:k=group[a];f=geom[b];sign=-1.
                else:continue
                contact[i,k,f]=True
                mj.mj_contactForce(m,d,j,cf)
                if cf[0]<eps:continue
                force[i,k,f]+=cf[0]
                vec[i,k]+=sign*cf[0]*c.frame[:3]
        mj.mj_step(m,d)
    dif=float(np.max(abs(force[high].sum(axis=2)-F[high])))
    assert err<1.e-7 and dif<1.e-5,(err,dif)
    def angle(N):return np.degrees(np.arctan2(-(N@X),N@Z))
    theta=angle(vec);pair=angle(vec[:,:2].sum(axis=1))
    grade=s.g.high_deg;dtheta=abs(theta-grade)
    valid=F>eps;feet=F[:,:2].sum(axis=1)
    enough=high&(F[:,2]>10.)&(feet>10.)
    qualifies=enough&(chest>10.)
    exclusive=contact[:,:,main]&(contact.sum(axis=2)==1)
    original=exclusive&(np.abs(y['contact_grade_deg']-grade)<1.e-5)
    exact=enough&np.all(original|~valid,axis=1)
    strict=exact&(chest>10.)
    spans=bounds(strict,dt)
    previous=OUT/(name+'_straight.json')
    if previous.exists():
        prior=get(name,'_straight')['rows'][0]
        assert prior['simultaneous_and_chest']==spans and prior['qhash']==meta['qhash']
    if strict.any():
        first_idx=int(np.flatnonzero(strict)[0]);stop_idx=int(np.flatnonzero(strict)[-1]+1)
    else:first_idx=int(idx[0]);stop_idx=last
    times=np.arange(n)
    core=(times>=first_idx)&(times<stop_idx)
    holes=core&~strict
    other=np.arange(len(names))!=main
    shared=contact[:,:,other].any(axis=2)&valid
    alt=force[:,:,other].sum(axis=2)
    def flags(mask):
        n=int(mask.sum())
        if not n:return dict(frames=0)
        masks={
            'weak_feet':feet<=10.,'weak_chest':chest<=10.,'weak_ball':F[:,2]<=10.,
            'second_foot_ground_geometry':shared[:,:2].any(axis=1),
            'second_ball_ground_geometry':shared[:,2],
            'actual_nonstraight_foot_force':alt[:,:2].sum(axis=1)>eps,
            'actual_nonstraight_ball_force':alt[:,2]>eps,
            'other_geometry_without_force':shared.any(axis=1)&(alt.sum(axis=1)<=eps),
            'only_straight_but_different_normal':np.any(exclusive&valid&(np.abs(y['contact_grade_deg']-grade)>=1.e-5),axis=1),
            'no_straight_under_loaded_foot':np.any(valid[:,:2]&~contact[:,:2,main],axis=1),
            'no_straight_under_ball':~contact[:,2,main],
        }
        report={k:int((mask&v).sum()) for k,v in masks.items()}
        faces={}
        for j,label in enumerate(names):
            f=force[mask,:,j]
            if not contact[mask,:,j].any():continue
            faces[label]=dict(geometry_frames=contact[mask,:,j].sum(axis=0).tolist(),
                force_frames=(f>eps).sum(axis=0).tolist(),peak_N=f.max(axis=0).tolist(),impulse_Ns=(dt*f.sum(axis=0)).tolist())
        single=theta[mask,:2][valid[mask,:2]]
        fextra=alt[mask,:2].sum(axis=1);fm=feet[mask]
        return dict(frames=n,causes=report,terrain=faces,min_chest_N=float(chest[mask].min()),
            min_sole_pair_N=float(fm.min()),min_ball_ground_N=float(F[mask,2].min()),
            ball_deg=[float(theta[mask,2].min()),float(theta[mask,2].max())],
            active_feet_deg=[float(single.min()),float(single.max())],
            sole_pair_deg=[float(pair[mask].min()),float(pair[mask].max())],
            other_foot_load_N_mean_peak=[float(fextra.mean()),float(fextra.max())],
            other_foot_normal_impulse_share=float(fextra.sum()/fm.sum()),
            other_foot_fraction_peak=float((fextra/np.maximum(fm,eps)).max()))
    def summarize(mask):
        row=bounds(mask,dt)
        if row['frames']:
            i,j=max(runs(mask),key=lambda x:x[1]-x[0]);i=int(i);j=int(j)
            row['longest_alternation']=dominance(F,spot,i,j,dt)
            row['longest_coverage']=flags((times>=i)&(times<j))
            row['longest_ball_progress_m']=float(y['ball_center_path'][j]-y['ball_center_path'][i])
        return row
    windows={}
    for deg in (.1,.5):
        base=qualifies&(dtheta[:,2]<=deg)
        all_feet=base&np.all((dtheta[:,:2]<=deg)|~valid[:,:2],axis=1)
        combined=base&(np.abs(pair-grade)<=deg)
        windows[str(deg)]=dict(each_loaded_foot=summarize(all_feet),pair=summarize(combined))
        print(name,deg,'individual, combined',[(r.get('longest_s'),r.get('longest_alternation',{}).get('transfers')) for r in windows[str(deg)].values()],flush=True)
    events=[]
    for i,j in runs(holes):
        z=slice(i,j)
        events.append(dict(t_start=float(t[i]),t_stop=float(t[j]),frames=int(j-i),
            extra_foot_peak_N=float(alt[z,:2].sum(axis=1).max()),
            extra_ball_peak_N=float(alt[z,2].max()),
            extra_ground=[names[k] for k in range(len(names)) if k!=main and contact[z,:,k].any()]))
    grade_before=np.degrees(s.angles[s.pre-1])+s.g.initial_deg
    result=dict(name=name,qhash=meta['qhash'],max_state_error=err,max_load_error_N=dif,
          last_chord_deg=float(grade_before),angular_gap_deg=float(grade-grade_before),
          geometric_burial_at_1m_mm=float(1000.*np.sin(np.deg2rad(grade-grade_before))),
          strict=spans,strict_without_chest=bounds(exact,dt),envelope_interval_s=[float(t[first_idx]),float(t[stop_idx])],
          envelope=flags(core),breaks=flags(holes),interruption_count=len(events),interruptions=events,
          effective_windows=windows)
    print(name,'envelope',result['envelope_interval_s'],'breaks',len(events),result['breaks']['frames'],result['breaks'].get('causes'),flush=True)
    return result

def run(tag,names):
    p=OUT/(tag+'.json')
    if p.exists():raise FileExistsError(p)
    rows=[measure(name) for name in names]
    p.write_text(json.dumps(dict(rows=rows,notes=[
        'Replay original 500 Hz commands from the initial state until the ball exits the declared high straight. No state is injected after initialization.',
        'At each contact, multiply normal load by the unit normal from ground to body. The vector sum excludes friction. Grade is atan2(-horizontal,vertical) in degrees.',
        'Combined-foot angles use the vector sum of both feet. The individual test includes every foot carrying more than 1e-8 N.',
        'Both angular criteria retain the ball-center station requirement, chest above 10 N, both feet together above 10 N, and the ball-ground normal above 10 N.',
        'The strict single-ground-geometry criterion is retained. Alternative tolerance windows do not change pass/fail.',
        'The interruption envelope extends from the first strict sample through the last strict sample. Cause counts can overlap.',
        'Terrain arrays are left foot, right foot, ball. Intervals are half-open.']),indent=2),encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('names',nargs='+')
    run(**vars(p.parse_args()))
