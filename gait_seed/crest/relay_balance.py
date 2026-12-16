"""Measure actual cessation of pushing, coast and the standing posture."""
from relay_verify import open_case
from summit import *
import argparse

def switches(force,weight,dt):
    fraction=force/np.maximum(1.e-8,force.sum(axis=1,keepdims=True))
    tag=np.zeros(len(force),dtype=int)
    for i in range(2):tag[(fraction[:,i]>=.7)&(force[:,i]>12.)]=i+1
    edges=np.r_[0,np.flatnonzero(tag[1:]!=tag[:-1])+1,len(tag)]
    previous=0;end=0;both=[]
    for a,b in zip(edges[:-1],edges[1:]):
        if not tag[a] or b-a<round(.03/dt):continue
        if previous and previous!=tag[a]:
            overlap=weight[max(0,end-round(.04/dt)):a+round(.04/dt)].min(axis=1)>10.
            r=np.diff(np.r_[0,overlap.astype(int),0])
            both.append(dt*float((np.where(r==-1)[0]-np.where(r==1)[0]).max()) if overlap.any() else 0.)
        previous=tag[a];end=b
    return dict(events=len(both),dual_load=sum(k>0. for k in both),
                median_overlap_ms=1000.*float(np.median(both)) if both else None)

def summarize(name):
    m,s,cfg,meta,x=open_case(name)
    a=np.load(OUT/(name+'_audit.npz'));v=x['qvel'];q=x['qpos'];t=x['t']
    report=json.loads((OUT/(name+'_audit.json')).read_text())
    if report['qpos_sha256']!=meta['qhash']:raise ValueError('State mismatch.')
    dt=cfg.dt;F=a['sphere_wrench'];hand=a['hand_N'];grade=a['grade_ball']
    angle=np.deg2rad(grade-cfg.slope)
    e=np.stack([np.cos(angle),np.zeros_like(t),np.sin(angle)],axis=1)
    push=np.maximum(0.,np.einsum('nkj,nj->nk',F[:,:2,:3],e))
    w=np.einsum('nkj,nj->nk',F[:-1],.5*(v[:-1,35:41]+v[1:,35:41]))*dt
    mask=grade>=5.
    last=np.where(hand.sum(axis=1)>1.e-6)[0][-1]+1
    if last>=len(t):raise ValueError('No release detected.')
    speed=np.linalg.norm(v[:,35:38],axis=1)
    spin=np.linalg.norm(v[:,38:41],axis=1)
    motion=np.maximum.accumulate(speed[::-1])[::-1]
    still=np.flatnonzero((motion<.005)&(np.arange(len(t))>=last))
    kinetic=.5*cfg.mass*(speed**2+cfg.kappa*cfg.R**2*spin**2)
    d=mj.MjData(m);d.qpos[:]=q[-1];mj.mj_forward(m,d)
    bounds=report.get('transfer_window_bounds_s',[report['first_chest_10N_s'],report['last_chest_10N_s']])
    entering=mask&(t<bounds[0]-.6)
    returning=mask&(t>bounds[1]+.6)
    data=dict(source=name,qhash=meta['qhash'],physical_checks=report['checks'],
              handoffs_before_chest=switches(push[entering],hand[entering],dt),
              handoffs_after_chest=switches(push[returning],hand[returning],dt),
              handoffs_gravity_loaded=switches(push[mask],hand[mask],dt),
              handoffs_whole=switches(push,hand,dt),first_full_release_s=float(t[last]),
              release_speed_m_s=float(speed[last]),center_progress_after_release_m=float(a['ball_center_path'][-1]-a['ball_center_path'][last]),
              final_speed_mm_s=1000.*float(speed[-1]),first_stable_below_5mm_s=float(t[still[0]]) if len(still) else None,
              stable_below_5mm_s_duration=float(t[-1]-t[still[0]]+dt) if len(still) else 0.,
              first_rest_energy_J=float(kinetic[last]),residual_kinetic_J=float(kinetic[-1]),
              coast_surface_work_J=float(w[last:,2].sum()),coast_hands_work_J=float(w[last:,:2].sum()),
              coast_extra_work_J=float(w[last:,3:].sum()),max_abs_grade_in_coast=float(abs(grade[last:]).max()),
              final_feet_box_gap_to_deck_m=a['footprint_gap'][-1].tolist(),
              final_pelvis_height_m=float((d.qpos[:3]-s.last)@(-m.opt.gravity/9.81)),
              final_knee_rad=q[-1,[10,16]].tolist(),
              final_torso_pitch_deg=float(a['torso_world_pitch'][-1]),hands=[])
    for i,side in enumerate(('left','right')):
        p=d.site(side+'_palm').xpos;elbow=d.body(side+'_elbow_link').xpos
        shoulder=d.body(side+'_shoulder_pitch_link').xpos
        gap=min(mj.mj_geomDistance(m,d,m.geom(f'{side}_pad_{j}').id,m.geom('ball').id,2.,None) for j in range(9))
        data['hands'].append(dict(side=side,nearest_gap_to_ball_m=float(gap),
             wrist_below_shoulder_m=float((shoulder-p)@(-m.opt.gravity/9.81)),
             wrist_forward_of_shoulder_m=float((p-shoulder)@s.tangent),
             wrist_below_elbow_m=float((elbow-p)@(-m.opt.gravity/9.81))))
    data['tracked_stop_energy_residual_J']=float(
        kinetic[-1]-kinetic[last]-cfg.mass*m.opt.gravity@(q[-1,36:39]-q[last,36:39])-w[last:].sum())
    (OUT/(name+'_outcome.json')).write_text(json.dumps(data,indent=2),encoding='utf8')
    print(name,data['handoffs_gravity_loaded'],data['center_progress_after_release_m'],
          data['first_stable_below_5mm_s'],data['first_rest_energy_J'],data['coast_surface_work_J'])
    return data


def record(name,suffix=''):
    return json.loads((OUT/(name+suffix+'.json')).read_text(encoding='utf8'))

def inspect_rolling(name):
    m,s,cfg,meta,x=open_case(name)
    out=record(name,'_outcome')
    log=record(name,'_audit')
    if not meta['qhash']==out['qhash']==log['qpos_sha256']:raise ValueError('Hash mismatch.')
    a=np.load(OUT/(name+'_audit.npz'))
    t=x['t'];q=x['qpos'];v=x['qvel'];vel=v[:,35:38];W=a['sphere_wrench']
    if not np.array_equal(t,a['t']):raise ValueError('Wrong time axis.')
    M=cfg.mass;R=cfg.R;I=M*cfg.kappa*R**2;dt=cfg.dt
    theta=np.deg2rad(a['grade_ball']-cfg.slope)
    T=np.stack([np.cos(theta),np.zeros(len(t)),np.sin(theta)],axis=1)
    axis=np.zeros_like(T)
    w,b,c,d=q[:,39:43].T
    axis[:,0]=2.*(b*c+w*d)
    axis[:,1]=1.-2.*(b*b+d*d)
    axis[:,2]=2.*(c*d-w*b)
    omega=np.einsum('ni,ni->n',axis,v[:,38:41])
    vt=(vel*T).sum(axis=1)
    momentum=M*vt+I*omega/R
    q_direct=np.einsum('nki,ni->nk',W[:,:,:3],T)
    q_rot=np.einsum('nki,ni->nk',W[:,:,3:],axis)/R
    q_net=q_direct+q_rot
    turning=M*np.sum(vel[1:]*np.diff(T,axis=0),axis=1)/dt
    gravity=M*(T@m.opt.gravity)
    residual=np.diff(momentum)/dt-q_net[:-1].sum(axis=1)-gravity[:-1]-turning
    error=float(abs(residual).max())
    N=len(t)-1
    table=dict(name=name,qhash=meta['qhash'],raw_dt=dt,
               peak_rolling_residual_N=error,
               max_turning_term_N=float(abs(turning).max()),
               max_gravity_bias_N=float(abs(gravity+M*9.81*np.sin(np.deg2rad(a['grade_ball']))).max()),
               note='Q=F_t+M_y/R, using actual translational and angular velocities. Rotating basis impulse retained. The floor term includes all moments and contact offsets.',
               windows={})
    for label in ('gravity_loaded','upper_straight','before_chest','chest_core','after_chest','round','plateau','free_coast'):
        if label=='free_coast':
            i=round(out['first_full_release_s']/dt);j=N
        else:
            if label not in log['windows']:continue
            times=log['windows'][label];i=round(times['start']/dt);j=min(round(times['end']/dt),N)
        h=slice(i,j)
        total=q_net[h,:2].sum(axis=1)+q_net[h,4]
        from_moment=q_rot[h,:2].sum(axis=1)+q_rot[h,4]
        table['windows'][label]=dict(begin_s=t[i],end_s=t[j],speed_m_s=float(vt[h].mean()),
            max_turning_N=float(abs(turning[h]).max()),net_turning_Ns=float(turning[h].sum()*dt),
            mean_gravity_N=float(gravity[h].mean()),mean_floor_N=float(q_net[h,2].mean()),
            mean_direct_N=float((q_direct[h,:2].sum(axis=1)+q_direct[h,4]).mean()),mean_chest_rolling_N=float(q_net[h,4].mean()),
            mean_hands_rolling_N=float(q_net[h,:2].sum(axis=1).mean()),mean_moment_Nm=float(from_moment.mean()*R),
            mean_moment_drive_N=float(from_moment.mean()),
            fraction_drive_by_moment=float(from_moment.sum()/total.sum()) if abs(total.sum())>1.e-9 else None,
            mean_total_drive_N=float(total.mean()),mean_other_N=float(q_net[h,3].mean()),
            mean_abs_roll_error_mm_s=1000.*float(abs(vt[h]-R*omega[h]).mean()),
            peak_balance_error_N=float(abs(residual[h]).max()))
    k=round(out['first_full_release_s']/dt)
    table['coasts']=[]
    for dim in (6,4):
        # condim=4 retains sliding and twist but removes rolling resistance.
        p=make(s,cfg,probe='ball')
        if not np.all(p.pair_dim==6):raise ValueError('Expected 6D friction.')
        if dim==4:p.pair_dim[:]=4
        data=mj.MjData(p)
        data.qpos[:]=q[k,36:43];data.qvel[:]=v[k,35:41];mj.mj_forward(p,data)
        pos=np.empty((N+1-k,3));speed=np.empty(N+1-k)
        for i in range(len(speed)):
            pos[i]=data.qpos[:3];speed[i]=np.linalg.norm(data.qvel[:3])
            mj.mj_step(p,data)
        comparison=float(np.max(np.linalg.norm(pos-q[k:,36:39],axis=1)))
        sdecks=(pos-s.last)@s.tangent
        if not (sdecks.min()>0. and sdecks.max()<s.g.deck-.05):raise ValueError('Sphere left the plateau.')
        table['coasts'].append(dict(contact_dimension=dim,rolling_enabled=dim==6,
            duration_s=float((N-k)*dt),release_speed_m_s=float(speed[0]),
            free_travel_m=float(sdecks[-1]-sdecks[0]),final_speed_mm_s=float(1000.*speed[-1]),
            peak_position_deviation_mm=float(comparison*1000.),
            residual_deck_distance_m=float(s.g.deck-sdecks.max())))
    table['passed']=bool(error<1.e-6 and table['coasts'][0]['peak_position_deviation_mm']<.1)
    pth=OUT/(name+'_rolling.json')
    pth.write_text(json.dumps(table,indent=2),encoding='utf8')
    print(name,'error_N',error,'coast',table['coasts'],'passed',table['passed'])
    return table

