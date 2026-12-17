"""Direct single-face and measured support checks at the same seven cycles.

Check the crest climb with or without real chest contact. The predeclared
time interval follows the schedule, never the post-hoc contact mask.
"""
from tower_contact import runs, dominance, bounds
from relay_verify import open_case, OUT, mj, np
from relay_full import get
import argparse, hashlib, json

def palm_swaps(H,dt):
    leading=[]
    for k,side in enumerate(('left','right')):
        for i,j in runs((H[:,k]>=10.)&(H[:,k]>=.75*H.sum(axis=1))):
            if (j-i)*dt>=.10-1.e-12:leading.append((int(i),int(j),side))
    leading.sort()
    return sum(a[2]!=b[2] for a,b in zip(leading,leading[1:]))

def examine(name,diagnostic=False):
    m,s,sc,meta,x=open_case(name)
    dt=float(m.opt.timestep)
    assert dt==.002 and s.g.high_deg==19. and s.g.top=='arc'
    audit=get(name,'_audit')
    assert audit['checks']['actual_replay'] and audit['checks']['no_external_support']
    t=x['t'];q=x['qpos']
    assert hashlib.sha256(q.tobytes()).hexdigest()==audit['qpos_sha256']==meta['qhash']
    pure=meta.get('palms_only',False)
    if not diagnostic:
        proof=get(name,'_validated')
        assert proof['passed'] and len(proof['checks'])==23 and proof['hashes']['qpos']==meta['qhash']
    g=meta['gait'][0];R=meta['relay']
    origin=g['start']+.5*g['ramp'];period=2.*g['step_t']
    a,b=[round((origin+period*(R['back']-n))/dt) for n in (12,5)]
    assert b-a==round(7.*period/dt) and b<len(t)
    y=np.load(OUT/(name+'_audit.npz'))
    assert np.array_equal(t,y['t'])
    F=y['ground_N'];ch=y['chest_N'];H=y['hand_N']
    angle=y['contact_grade_deg'];station=y['ball_station'];loaded=F>1.e-8
    mask=(station>=s.lower.end)&(station<s.begin)
    floor={m.geom(k).id for k in s.faces};face=m.geom('straight').id
    ids=[m.geom(k).id for k in ('left_foot','right_foot','ball')]
    body={k:i for i,k in enumerate(ids)}
    d=mj.MjData(m);on=np.zeros((len(t),3),dtype=bool)
    T=s.tangents[s.pre];N=s.normals[s.pre];p=s.origin(s.lower.end)
    spot=np.full((len(t),2),np.nan)
    for i in np.flatnonzero(mask):
        d.qpos[:]=q[i];mj.mj_fwdPosition(m,d)
        faces=[set(),set(),set()]
        for c in d.contact:
            u,v=c.geom1,c.geom2
            if u in floor and v in body:faces[body[v]].add(u)
            if v in floor and u in body:faces[body[u]].add(v)
        on[i]=[a=={face} for a in faces]
        spot[i]=s.lower.end+(d.geom_xpos[ids[:2]]-p)@T
    on &= np.abs(angle-s.g.high_deg)<1.e-5
    valid=mask&on[:,2]&(F[:,2]>10.)&(F[:,:2].sum(axis=1)>10.)&np.all(on[:,:2]|~loaded[:,:2],axis=1)
    if pure:
        assert np.max(ch)<1.e-6
        upper=H.sum(axis=1)
    else:upper=ch
    eligible=valid&(upper>10.)
    i,j=max(runs(eligible),key=lambda r:r[1]-r[0])
    prop=x['F'][:,:2]
    def describe(i,j):
        k=slice(i,j);foot=F[k,:2].sum(axis=1);support=dominance(F,spot,i,j,dt)
        ok=eligible[k]
        f=prop[k];normal=f@N;shear=np.hypot(f@T,f[:,:,1]);sel=F[k,:2]>10.
        ratio=shear[sel]/normal[sel]
        assert np.min(normal[sel])>0.
        angles=angle[k][loaded[k]]
        return dict(interval_s=[float(t[i]),float(t[j])],samples=int(j-i),actual_s=float(dt*(j-i)),
            same_face_and_loaded_samples=int(ok.sum()),all_same_face_loaded=bool(ok.all()),
            first_failed_s=None if ok.all() else float(t[i+np.flatnonzero(~ok)[0]]),
            contact_angle_range_deg=[float(angles.min()),float(angles.max())],min_ball_ground_N=float(F[k,2].min()),
            min_foot_pair_N=float(foot.min()),min_drive_contact_N=float(upper[k].min()),
            foot_pair_peak_N=float(foot.max()),median_p95_peak_shear_over_normal=np.percentile(ratio,[50,95,100]).tolist(),
            fraction_soles_above_10N_at_mu_084=float(np.mean(ratio>=.84)),
            ball_station_m=[float(station[i]),float(station[j])],ball_path_m=float(y['ball_center_path'][j]-y['ball_center_path'][i]),
            palm_swaps=palm_swaps(H[k],dt),alternation=support)
    fixed=describe(a,b);longest=describe(i,j)
    print(name,'fixed',fixed['same_face_and_loaded_samples'],'/',fixed['samples'],
          'longest',longest['actual_s'],'foot exchanges',fixed['alternation']['transfers'],flush=True)
    return dict(name=name,qhash=meta['qhash'],palms_only=pure,diagnostic=diagnostic,
          strict=bounds(eligible,dt),fixed=fixed,longest=longest)

def run(tag,names,diagnostic=False):
    target=OUT/(tag+'.json')
    if target.exists():raise FileExistsError(target)
    rows=[examine(n,diagnostic) for n in names]
    yes=all(r['fixed']['all_same_face_loaded'] and r['fixed']['alternation']['transfers']>=3
            and min(r['fixed']['alternation']['same_foot_stride_mm'],default=-1)>0. for r in rows)
    doc=dict(rows=rows,passed=bool(yes and not diagnostic),notes=[
        'Fixed interval is [12,5) complete gait cycles before scheduled withdrawal, in chronological order.',
        'One straight only for the sphere and every loaded foot. More than 1e-8 N marks a loaded foot. A second face, even unloaded, disqualifies it.',
        'Each loaded body normal angle within 1e-5 degrees of 19 degrees. Sphere, combined sole and driving contact loads above 10 N each.',
        'Driving contact is the chest for relay, and the sum of palms for pure. Pure also requires zero chest load throughout.',
        'Dominance changes require 100 ms at 75 percent of combined normal load. For hand exchanges the dominant palm must also have 10 N.',
        'Sole force ratios use per-foot resultant above 10 N, projected into straight-face axes. The longest run is descriptive only.'])
    target.write_text(json.dumps(doc,indent=2),encoding='utf8')
    if not (yes or diagnostic):raise RuntimeError('Fixed window not strictly single-face loaded')
    return doc

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('names',nargs='+');p.add_argument('--diagnostic',action='store_true')
    run(**vars(p.parse_args()))
