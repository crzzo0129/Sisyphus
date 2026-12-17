"""Perturb one sphere-pair parameter or the integration interval.

Every run starts at rest under the same precomputed full-state controller.
The short screen omits the mesh audit. Use run_rolling.py for verification.
"""
from scene import *
from sphere_contact import contact_model,contact_stats
from cycle_track import residual

def design():
    # Include the old pair, the solref-only control, and one-variable neighbors.
    yield 'original',.006,.94,.99,.0007,.002
    yield 'time_only',.018,.94,.99,.0007,.002
    for dt in (.002,.001,.0005):
        for w in (.00004,.00011):yield 'step',.018,.94,.98,w,dt
    for width in (30,35,45,50,65,85,95,100,120,130,135,145,160,200,240):
        yield 'width',.018,.94,.98,width/1e6,.002
    for tau in (.016,.017,.019,.020):
        for w in (.00004,.00011):yield 'time',tau,.94,.98,w,.002
    for d0,dmax in ((.935,.98),(.945,.98),(.94,.978),(.94,.982)):
        for w in (.00004,.00011):yield 'impedance',.018,d0,dmax,w,.002

def screen(s,sv,stop=None,transverse_mm=0.,observer=None,check_surface=False):
    m=s.m;d=s.d=mj.MjData(m)
    nctrl=s.N if stop is None else min(s.N,round(stop/s.step))
    d.qpos[:],d.qvel[:]=s.x0
    d.qpos[37]+=transverse_mm*.001
    samples=[]
    targets=s.u
    count=nctrl*s.k
    x=np.empty(count+1);x[0]=d.qpos[36]
    z=np.empty(count+1);z[0]=d.qpos[38]-R
    geom=m.geom
    sides=[[geom(f'{side}_pad_{j}').id for j in range(9)] for side in ('left','right')]
    palm={a:k for k,arr in enumerate(sides) for a in arr}
    allowed=set(palm)|{geom(a).id for a in ('chest_pad','back_guard','right_shoulder_roll_link','right_shoulder_yaw_link')}
    feet=set(s.feet)
    if check_surface:
        shoulder_names=('right_shoulder_roll_link','right_shoulder_yaw_link')
        shoulder={geom(label).id:i for i,label in enumerate(shoulder_names)}
        surface=[[],[]]
        probes=[('right_hip_roll_link','right_palm'),('right_hip_pitch_link','right_palm'),
            ('right_hip_roll_link','right_pad_8'),('left_hip_roll_link','left_palm'),('torso_link','left_wrist_roll_link'),
            ('chest_pad','left_shoulder_yaw_link'),('torso_link','left_shoulder_yaw_link'),('left_palm','right_palm'),
            ('left_hip_yaw_link','right_hip_yaw_link'),('left_foot','right_foot')]
        ids=[(geom(x).id,geom(y).id) for x,y in probes]
        clear=np.full(len(ids),.02)
    N=np.zeros((count,6))
    tau=np.empty(count);margin=np.empty(count)
    force=np.empty(6)
    idx=0;external=False
    for i in range(nctrl):
        e=residual(m,d.qpos,d.qvel,s.q[i],s.v[i])
        d.ctrl[:]=np.clip(targets[i]+(s.feed[i]-s.K[i]@e),s.low,s.high)
        s.control(i,sv)
        for _ in range(s.k):
            mj.mj_step(m,d)
            for h,c in enumerate(d.contact):
                a,b=c.geom
                mj.mj_contactForce(m,d,h,force)
                if s.floor in (a,b):
                    g=a if b==s.floor else b
                    N[idx,0 if g==s.ball else 4 if g in feet else 5]+=force[0]
                elif s.ball in (a,b):
                    g=a if b==s.ball else b
                    N[idx,1]+=force[0]
                    if check_surface and force[0]>0. and g in shoulder:
                        link=shoulder[g]
                        gap=mesh_query(m,d,shoulder_names[link],center=d.geom_xpos[s.ball])[0]
                        surface[link].append((idx*s.dt,gap*1e3,force[0]))
                    if g in palm:N[idx,2+palm[g]]+=force[0]
                    elif g not in allowed:N[idx,5]+=force[0]
                else:N[idx,5]+=force[0]
            if np.any(d.qfrc_applied) or np.any(d.xfrc_applied):external=True
            margin[idx]=np.minimum(d.qpos[7:36]-s.low,s.high-d.qpos[7:36]).min()
            tau[idx]=np.max(np.abs(d.qfrc_actuator[6:35])/s.limits)
            idx+=1
            x[idx]=d.qpos[36]
            z[idx]=d.qpos[38]-R
        if observer is not None and i<32:
            samples.append(d.qpos[7:36].copy())
            if i==31:targets=observer(np.asarray(samples))
        if check_surface:
            for n,(a,b) in enumerate(ids):
                clear[n]=min(clear[n],mj.mj_geomDistance(m,d,a,b,.02,None))
        if np.linalg.norm(e[:3])>.18 or abs(e[35])>.30:break
    G,H,L,T,S,extra=N[:idx].T
    gc=contact_stats(G,z[:idx],s.dt)
    entry=min(idx,s.cuts[0]*s.k)
    duration=idx*s.dt
    mm=x[:idx+1]*1000.
    feet=np.degrees(np.arctan2(d.geom_xmat[s.feet,3],d.geom_xmat[s.feet,0]))
    heading=abs(np.degrees(np.arctan2(d.xmat[s.torso,3],d.xmat[s.torso,0])))
    r=dict(interval_s=s.dt,duration_s=duration,sphere_ground=gc,pressure_min_N=H.min(),pressure_max_N=H.max(),
           support_min_N=S.min(),qmargin_rad=margin[:idx].min(),torque_fraction=tau[:idx].max(),external=external,
           impulse_extra_Ns=extra.sum()*s.dt,entry_mm=mm[entry]-mm[0],dual_fraction=np.mean((L[:entry]>5.)&(T[:entry]>5.)),
           heading_abs_deg=heading,feet_abs_deg=abs(feet),progress_mm=mm[-1]-mm[0],
           retreat_mm=np.max(np.maximum.accumulate(mm)-mm),end_speed_mm_s=np.linalg.norm(d.qvel[35:38])*1000.)
    issues=r['failures']=[]
    if idx<s.N*s.k:issues.append('tracking')
    if not gc['accepted'] or z[idx]>1e-12:issues.append('ground')
    if min(H)<5. or min(S)<20. or r['impulse_extra_Ns']>1e-7 or external:issues.append('support')
    if r['qmargin_rad']<0. or r['torque_fraction']>1.00001:issues.append('limit')
    if r['entry_mm']<400. or r['dual_fraction']<.99:issues.append('entry')
    if r['progress_mm']<3500. or heading<174. or min(abs(feet))<170.:issues.append('progress')
    if r['retreat_mm']>=20.:issues.append('retreat')
    if r['end_speed_mm_s']>5.:issues.append('stop')
    if check_surface:
        r['clearance_mm_20ms']=clear.min()*1e3
        r['nearest_pair']=probes[np.argmin(clear)]
        if min(clear)<0.:issues.append('clearance')
        r['surface']={}
        for label,records in zip(shoulder_names,surface):
            if not records:continue
            vals=np.array(records)
            bad=vals[:,1]>0.
            r['surface'][label]=dict(n=len(records),miss=bad.sum(),max_gap_mm=vals[:,1].max(),
                    min_gap_mm=vals[:,1].min(),miss_impulse_Ns=s.dt*vals[bad,2].sum())
            if bad.any() and 'shoulder mesh' not in issues:issues.append('shoulder mesh')
    r['success']=not issues
    return r

def evaluate(base,sv,tag='rolling30_scan',indices=None):
    path=OUT/(tag+'.json')
    rows=json.loads(path.read_text(encoding='utf8')) if indices and path.exists() else {}
    for i,(axis,tau,d0,dmax,w,dt) in enumerate(design()):
        if indices and i not in indices:continue
        s=contact_model(base,tau,(d0,dmax,w),dt)
        r=screen(s,sv)
        r.update(axis=axis,tau=tau,d0=d0,dmax=dmax,width_um=w*1e6)
        rows[str(i)]=r
        print(i,axis,tau,w,dt,'ground',r['sphere_ground']['below_10N'],'qmargin',round(r['qmargin_rad'],5),
           'retreat',round(r['retreat_mm'],3),'failure',r['failures'],flush=True)
        dump(path,rows)
    return rows
if __name__=='__main__':
    from run_long import build_long,load_case
    base,sv=build_long(load_case('long30'))
    evaluate(base,sv,indices=[int(i) for i in sys.argv[1:]])
