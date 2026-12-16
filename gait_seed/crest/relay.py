"""Full free-root hand / sternum / hand experiments on a rigid hill."""
from relay_path import *
import time

def observe(sim,trace,t):
    m,d=sim.m,sim.d;ref=sim.ref
    rec=dict(sim.ctl.log)
    rec.setdefault('pad_delta',np.zeros(29))
    if len(rec['sol'])==55:rec['sol']=np.r_[rec['sol'],np.zeros(3)]
    rec['base']=ref.world(rec['base']);rec['bref']=ref.world(rec['bref'])
    rec.setdefault('gap',capsule(m,d)[2]);rec.setdefault('gap_ref',rec['gap'])
    rec.setdefault('alpha',0.);rec.setdefault('chest_ref',0.)
    pad=np.zeros((2,9));sole=np.zeros((2,2))
    F,M,active,bad=contact_metrics(m,d,pad,sim.labels,sim.sites,sole)
    chest=0.;chest_force=np.zeros(3);chest_moment=np.zeros(3)
    events=[]
    for label,force in bad:
        if label=='chest_pad':chest+=force
        else:events.append((label,force))
    # The original two-arm reporter attaches any sphere contact that is
    # neither a right hand nor terrain to the left wrist. Remove the chest
    # contribution and store its force and moment at the chest body origin.
    if chest:
        vec=np.empty(6);body=m.body('torso_link').id
        for j,c in enumerate(d.contact):
            if {sim.labels[c.geom1],sim.labels[c.geom2]}!={'ball','chest_pad'}:continue
            mj.mj_contactForce(m,d,j,vec)
            if vec[0]<1.e-6:continue
            sign=1. if sim.labels[c.geom1]=='ball' else -1.
            force=sign*(c.frame.reshape(3,3).T@vec[:3])
            F[2]-=force;M[2]-=np.cross(c.pos-d.site_xpos[sim.sites[2]],force)
            active[0]-=int(vec[0]>.5)
            chest_force+=force;chest_moment+=np.cross(c.pos-d.xpos[body],force)
    rec.update(t=t,qpos=d.qpos.copy(),qvel=d.qvel.copy(),ctrl=d.ctrl.copy(),tau=d.qfrc_actuator[6:35].copy(),
               F=F,M=M,act=np.asarray(active),bad=sum(a[1] for a in events),pad_N=pad,sole_metrics=sole,
               chest_N=chest,F_chest_world=chest_force,M_chest_world=chest_moment,
               station=ref.s,ball_station=ref.sb,grade=sim.grade.initial_deg+math.degrees(ref.alpha),
               grade_ball=sim.grade.initial_deg+math.degrees(ref.beta),blend=ref.h)
    trace.append(rec)
    return rec,events

def stats(sim,a):
    q=a['qpos'];v=a['qvel'];t=a['t'];m=sim.m
    dt=sim.scene.dt
    margin=np.minimum(q[:,7:36]-m.jnt_range[1:30,0],m.jnt_range[1:30,1]-q[:,7:36])
    hand=a['pad_N'].sum(axis=2)
    chest=a['chest_N']
    hip=(q[:,:3]-sim.surface.last)@sim.surface.tangent
    contact=chest>10.
    support=a['sole_metrics'][:,:,0]
    pitches=2*np.arctan2(q[:,5],q[:,3])+q[:,21]-math.radians(sim.grade.initial_deg)
    end=t>t[-1]-1.
    index=lambda h:float(t[np.flatnonzero(h)[0]]) if h.any() else None
    last=lambda h:float(t[np.flatnonzero(h)[-1]]) if h.any() else None
    drive=hand.sum(axis=1)+chest
    s=sim.surface
    u=np.array([s.project(pt) for pt in q[:,36:39]])
    angle=np.array([s.angle(k) for k in u]);x=u-sim.scene.R*angle
    loaded=(sim.scene.slope+np.rad2deg(angle))>=5.
    z=(q[:,36:39]-s.last)@s.tangent
    return dict(end_s=float(t[-1]+dt),min_joint_rad=float(margin.min()),argmin_joint=m.joint(1+margin.min(axis=0).argmin()).name,
       leg_min_rad=float(q[:,[10,16]].min()),ball_highest_deg=float(a['grade_ball'].max()),
       maximum_torque_fraction=float(np.max(abs(a['tau']/m.jnt_actfrcrange[1:30,1]))),
       min_combined_N=float(drive[loaded].min()),weak_hand_frames=int((drive[loaded]<10.).sum()),
       min_foot_N=float(support.sum(axis=1).min()),foot_weak_frames=int((support.sum(axis=1)<10.).sum()),
       x_progress_m=float(x[-1]-x[0]),rollback_mm=float(1.e3*(np.maximum.accumulate(x)-x).max()),
       max_lateral_ball_m=float(abs(q[:,37]).max()),max_lateral_base_m=float(abs(q[:,1]).max()),
       deck_ball_m=float(z[-1]),deck_pelvis_m=float(hip[-1]),no_contact_while_loaded_s=float(dt*(drive[loaded]<1.e-6).sum()),
       final_second_speed_base_mm_s=float(np.linalg.norm(v[end,:3],axis=1).max()*1e3),
       final_second_speed_ball_mm_s=float(np.linalg.norm(v[end,35:38],axis=1).max()*1e3),
       terminal_single_foot_N=float(support[end].min()),unexpected_N=float(a['bad'].max()),
       chest_first_s=index(contact),chest_last_s=last(contact),chest_contact_s=float(dt*contact.sum()),
       chest_max_N=float(chest.max()),palm_max_N=float(hand.max()),
       chest_fraction=float(chest[contact].sum()/drive[contact].sum()) if contact.any() else 0.,
       mean_pitch_in_chest_deg=float(np.rad2deg(pitches[contact].mean())) if contact.any() else None,
       last_hand_s=last(hand.sum(axis=1)>1.e-6),max_violation=float(a['viol'].max()))

def integrate(sim,end=None,begin=0.,verbose=0,quick=False):
    m,d=sim.m,sim.d;dt=sim.scene.dt
    t0=time.time()
    deadline=end or sim.ref.end
    logs=[];bad={};reason='complete'
    for i in range(round(begin/dt),round(deadline/dt)):
        t=i*dt
        mj.mj_forward(m,d)
        try:d.ctrl[:]=sim.action(t)
        except (RuntimeError,np.linalg.LinAlgError) as exc:
            reason='solver '+str(exc);break
        mj.mj_forward(m,d)
        rec,events=observe(sim,logs,t)
        for name,n in events:bad[name]=max(bad.get(name,0.),float(n))
        if verbose and i%verbose==0:
            print('t %.3f s %.3f grade %.1f / %.1f b%+.1f y%+.1f gap%+.1f N%.1f+%.1f+%.1f a%.2f q%.3f bad%.1f'%(
               t,rec['station'],rec['grade'],rec['grade_ball'],1e3*(d.qpos[36]-rec['bref'][0]),1e3*d.qpos[37],
               1e3*rec['gap'],*rec['pad_N'].sum(axis=1),rec['chest_N'],rec['alpha'],
               min(d.qpos[10],d.qpos[16]),rec['bad']),flush=True)
        if np.any(d.qfrc_applied) or np.any(d.xfrc_applied):raise ValueError('External load.')
        mj.mj_step(m,d)
        if sim.ref.local(d.qpos[:3])[2]<.47 or abs(d.qpos[1])>.26 or abs(d.qpos[37])>.24:
            reason='unstable';break
        if quick and rec['bad']>10.:reason='other_contact';break
    assert np.array_equal(sim.world_gravity,m.opt.gravity)
    sim.elapsed=time.time()-t0
    data={k:np.asarray([z[k] for z in logs]) for k in logs[0]}
    return data,reason,bad

def run(name,cfg,end=None,verbose=0,palms_only=False):
    if (OUT/(name+'.npz')).exists() or (OUT/(name+'.json')).exists():raise FileExistsError(name)
    sim,p,f,r,relay,stop,xml=construct(cfg)
    if palms_only:
        # Leave the chest pad in the physical scene. Use the same palm
        # controller throughout instead of exchanging load with the chest.
        sim.ctl.action=relay.original
    a,reason,bad=integrate(sim,end,verbose=verbose)
    values=stats(sim,a)
    info=report(p,sim,a)
    meta=dict(crossing=asdict(p),scene=asdict(sim.scene),hill=asdict(sim.surface.g),gravity=sim.world_gravity.tolist(),
        relay=asdict(cfg),score=values,events=bad,reason=reason,finish=asdict(f),recovery=asdict(r),
        choice=stop.est.choice if stop else None,version=mj.__version__,gait=[asdict(g) for g in [sim.ref.a,sim.ref.b,sim.ref.c]],
        gains=[asdict(k) for k in [sim.k0,sim.k1,sim.k2]],results=info,qhash=hashlib.sha256(a['qpos'].tobytes()).hexdigest())
    if palms_only:meta['palms_only']=True
    print(name,reason,values,bad,flush=True)
    np.savez_compressed(OUT/(name+'.npz'),**a,meta=json.dumps(meta))
    (OUT/(name+'_scene.xml')).write_text(xml,encoding='utf8')
    (OUT/(name+'.json')).write_text(json.dumps(meta,indent=2),encoding='utf8')
    return values

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('--end',type=float)
    ap.add_argument('--palms-only',action='store_true')
    ap.add_argument('--verbose',type=int,default=0)
    for k,v in vars(Relay()).items():
        parse=(lambda x:tuple(map(float,x.split(',')))) if isinstance(v,tuple) else (type(v) if type(v)!=bool else lambda x:x in ('1','true','yes'))
        ap.add_argument('--'+k,type=parse,default=v)
    args=ap.parse_args();OUT.mkdir(exist_ok=True)
    run(args.tag,Relay(**{k:getattr(args,k) for k in vars(Relay())}),args.end,args.verbose,args.palms_only)
