"""A contiguous, strict same-plane contact witness with actual support exchanges.

A qualifying frame requires the ball projection on the upper straight. The
ball and every loaded foot touch that one piece of collision geometry only,
with the actual normal-load-weighted inclination matching the slope. Both
the sum of foot normal loads and the chest load must exceed 10 N. This
analysis only classifies samples from an independent trajectory replay.
"""
from grade_windows import bounds
from load_audit import measure
from relay_verify import open_case,OUT,mj,np
from relay_full import get
import argparse,hashlib,json

def runs(mask):
    edge=np.diff(np.r_[0,np.asarray(mask,dtype=np.int8),0])
    return list(zip(np.flatnonzero(edge>0),np.flatnonzero(edge<0)))

def dominance(F,spot,i,j,dt):
    events=[]
    for side in range(2):
        strong=F[i:j,side]>=.75*F[i:j,:2].sum(axis=1)
        for a,b in runs(strong):
            a+=i;b+=i
            if (b-a)*dt<.10-1.e-12:continue
            x=spot[a:b,side]
            assert np.isfinite(x).all()
            events.append(dict(start_s=float(a*dt),end_s=float(b*dt),side=['left','right'][side],
                normal_min_N=float(F[a:b,side].min()),nominal_station_m=float(np.median(x)),
                station_span_mm=float(np.ptp(x)*1.e3)))
    events.sort(key=lambda x:x['start_s'])
    alternating=[]
    for z in events:
        if alternating and z['side']==alternating[-1]['side']:
            if (z['end_s']-z['start_s'])>(alternating[-1]['end_s']-alternating[-1]['start_s']):alternating[-1]=z
        else:alternating.append(z)
    forward=np.diff([r['nominal_station_m'] for r in alternating])
    same_side=np.asarray([z['nominal_station_m'] for z in alternating])
    stride=same_side[2:]-same_side[:-2]
    return dict(strong_support_bouts=events,alternating=alternating,transfers=max(0,len(alternating)-1),
        alternate_step_mm=(1.e3*forward).tolist(),same_foot_stride_mm=(1.e3*stride).tolist())

def evaluate(name,require=True):
    m,s,sc,meta,x=open_case(name)
    proof=get(name,'_validated')
    a=get(name,'_audit')
    assert a['checks']['actual_replay'] and a['checks']['no_external_support']
    if require:assert proof['passed'] and len(proof['checks'])==23
    assert abs(s.g.high_deg-19.)<1.e-9 and s.g.top=='arc'
    dt=float(m.opt.timestep)
    assert abs(dt-.002)<1.e-12
    y=np.load(OUT/(name+'_audit.npz'))
    q=x['qpos'];t=x['t']
    assert np.array_equal(t,y['t'])
    assert hashlib.sha256(q.tobytes()).hexdigest()==meta['qhash']==proof['hashes']['qpos']==a['qpos_sha256']
    F=y['ground_N'];ch=y['chest_N'];hand=y['hand_N'];grade=y['contact_grade_deg']
    loaded=F>1.e-8
    station=y['ball_station']
    on_segment=(station>=s.lower.end)&(station<s.begin)
    terrain={m.geom(k).id:k for k in s.faces};straight=m.geom('straight').id
    ids=[m.geom(k).id for k in ['left_foot','right_foot','ball']]
    groups={v:j for j,v in enumerate(ids)}
    world=mj.MjData(m);on=np.zeros((len(t),3),bool)
    T=s.tangents[s.pre];N=s.normals[s.pre];o=s.origin(s.lower.end)
    spot=np.full((len(t),2),np.nan)
    for i in np.where(on_segment)[0]:
        world.qpos[:]=q[i]
        mj.mj_fwdPosition(m,world)
        contacts=[set(),set(),set()]
        for c in world.contact:
            g,h=c.geom1,c.geom2
            if g in terrain and h in groups:contacts[groups[h]].add(g)
            if h in terrain and g in groups:contacts[groups[g]].add(h)
        on[i]=[g=={straight} for g in contacts]
        spot[i]=s.lower.end+(world.geom_xpos[ids[:2]]-o)@T
    on &= np.abs(grade-s.g.high_deg)<1.e-5
    high=on_segment&on[:,2]&(F[:,2]>10.)&(F[:,:2].sum(axis=1)>10.)&np.all(on[:,:2]|~loaded[:,:2],axis=1)
    strict=high&(ch>10.)
    row=dict(name=name,qhash=meta['qhash'],passed_validation=proof['passed'],ball_segment=bounds(on_segment,dt),
        simultaneous=bounds(high,dt),simultaneous_and_chest=bounds(strict,dt),
        straight_limits_m=[s.lower.end,s.begin],frames=int(len(t)))
    i,j=max(runs(strict),key=lambda z:z[1]-z[0],default=(0,0))
    if i==j:
        row.update(witness=None,multiple_transfers=False)
        print(name,'no same-plane chest interval')
        return row
    i=int(i);j=int(j)
    assert 0<i<j<len(t)
    k=slice(i,j)
    f=x['F'][k,:2];normal=f@N
    tangent=np.dstack((f@T,f[:,:,1]))
    shear=np.linalg.norm(tangent,axis=2)
    main=F[k,:2]>10.
    assert (normal[main]>0.).all()
    mu=shear[main]/normal[main]
    angular=grade[k][loaded[k]]
    foot=F[k,:2].sum(axis=1)
    support=dominance(F,spot,i,j,dt)
    strong=support['transfers']>=3 and all(z>0. for z in support['same_foot_stride_mm'])
    t0,t1=float(t[i]),float(t[j])
    force=measure(name,t0,t1) if proof['passed'] else None
    qvel=x['qvel']
    omega=qvel[k,6:35]
    tau=y['actuator_torque'][k]
    forward=float(y['ball_center_path'][j]-y['ball_center_path'][i])
    work=np.maximum(0.,tau*omega).sum()*dt
    witness=dict(first_frame=i,end_exclusive=j,period_s=[t0,t1],frames=j-i,duration_s=dt*(j-i),
         actual_grade_min_max_deg=[float(angular.min()),float(angular.max())],
         loaded_sole_samples=int(loaded[k,:2].sum()),chest_N_min_mean_max=[float(v) for v in (ch[k].min(),ch[k].mean(),ch[k].max())],
         foot_pair_N_min_mean_max=[float(v) for v in (foot.min(),foot.mean(),foot.max())],
         ball_ground_min_N=float(F[k,2].min()),chest_share=float(ch[k].sum()/(ch[k].sum()+hand[k].sum())),
         mean_world_torso_pitch_deg=float(y['torso_world_pitch'][k].mean()),
         sole_force_ratio_p50_p95_max=np.percentile(mu,[50.,95.,100.]).tolist(),
         slip_foot_mm_s=float(1.e3*y['sum_force_times_slip'][k,:2].sum()/foot.sum()),
         slip_ball_mm_s=float(1.e3*y['sum_force_times_slip'][k,2].sum()/F[k,2].sum()),
         slip_chest_mm_s=float(1.e3*y['chest_slip_times_force'][k].sum()/ch[k].sum()),
         slip_palm_mm_s=float(1.e3*y['hand_force_times_slip'][k].sum()/max(1.e-9,hand[k].sum())),
         ball_progress_m=forward,center_projection_station_m=[float(station[i]),float(station[j])],
         cumulative_positive_joint_work_J=float(work),alternation=support,force=force)
    print(name,'strict interval',t0,t1,'duration',dt*(j-i),'transfers',support['transfers'],
          'travel',forward,'mean chest',float(ch[k].mean()),'pass',strong,flush=True)
    row.update(witness=witness,multiple_transfers=strong)
    return row

def run(tag,names,diagnostic=False):
    path=OUT/(tag+'.json')
    if path.exists():raise FileExistsError(path)
    values=[evaluate(name,not diagnostic) for name in names]
    d=dict(rows=values,notes=[
        'The longest unbroken same-plane chest interval is selected by the same geometric and load gates as grade_windows.py.',
        'Every sample contains chest load above 10 N, normal load above 10 N at the ball and above 10 N on the two feet combined.',
        'A loaded foot carries more than 1e-8 N. Any adjacent ground geometry in contact disqualifies a loaded body, even when that geometry is unloaded.',
        'Dominance requires at least 75 percent of the foot-pair normal load on one foot continuously for 100 ms. Repeated same-side bouts do not add an exchange.',
        'The multiple-transfer flag requires three or more exchanges and positive same-foot strides. It does not replace the independent 23 checks.',
        'Station under each foot is the median projected geometric box center during its dominant bout. Surface shear divided by normal load counts each foot above 10 N.',
        'Work uses positive actuator torque times instantaneous joint speed, with a left-endpoint 2 ms sum. It omits electrical losses and recovery.',
        'Interval endpoints are half open. Every force comes from the independent physics replay.'])
    path.write_text(json.dumps(d,indent=2),encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('names',nargs='+')
    p.add_argument('--diagnostic',action='store_true')
    run(**vars(p.parse_args()))
