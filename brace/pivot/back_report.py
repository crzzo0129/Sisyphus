"""Independent, per-integration-step foot and rolling diagnostics for an uphill exit."""
from turn_control import *

def back_report(name,start=29.76,save=True):
    with np.load(OUT/(name+'.npz')) as data:
        t,q,v,u,f,P,labels,fr=data['t'],data['qpos'],data['qvel'],data['ctrl'],data['foot'],data['pressure'],list(data['names']),data['fr']
        task=Task(**json.loads(str(data['task'])))
    m,d,_=make_turn(task,True)
    d.qpos[:]=q[0];d.qvel[:]=v[0]
    k0=round(start/task.dt)
    heights=1e3*(q[k0:,36]-q[k0,36])
    across=1e3*(q[k0:,37]-q[k0,37])
    s=len(u)-k0
    soles=[m.geom(k+'_foot').id for k in ('left','right')]
    floor=m.geom('floor').id
    ball=m.geom('ball').id;back=m.geom('back_guard').id
    phi=np.zeros((s,2,2))
    slip=np.zeros((s,2));ww=np.zeros(6);vf=np.zeros(6)
    bottom=np.zeros((s,2));spin=np.zeros((s,3));fpush=np.zeros((s,3));base=np.zeros((s,3))
    for i,ctrl in enumerate(u):
        d.ctrl[:]=ctrl;mj.mj_step(m,d)
        if i<k0:continue
        j=i-k0
        base[j]=d.subtree_com[m.body('pelvis').id]
        spin[j]=matrix(q[i,39:43])@v[i,38:41]
        bottom[j]=v[i,35:37]+R*np.array([-spin[j,1],spin[j,0]])
        for h,c in enumerate(d.contact):
            a,b=c.geom
            mj.mj_contactForce(m,d,h,ww)
            if ww[0]<=0.:continue
            if ball in (a,b) and back in (a,b):
                vec=ww[:3]@c.frame.reshape(3,3)
                fpush[j]+=vec if b==ball else -vec
            if floor not in (a,b):continue
            g=a if b==floor else b
            if g not in soles:continue
            side=soles.index(g)
            r=c.pos-d.geom_xpos[g]
            lx=r@d.geom_xmat[g].reshape(3,3)[:,0]
            phi[j,side,int(lx>0.)]+=ww[0]
            mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_GEOM,g,vf,0)
            vel=vf[3:]+np.cross(vf[:3],r)
            slip[j,side]+=ww[0]*np.linalg.norm(vel[:2])
    assert np.allclose(d.qpos,q[-1],rtol=0.,atol=1e-10)
    N=phi.sum(axis=2)
    sole={}
    for k,side in enumerate(['left','right']):
        peak=np.argmax(N[:,k])
        loaded=N[:,k]>60.
        dual=np.min(phi[:,k],axis=1)
        sole[side]=dict(peak_N=N[peak,k],peak_s=t[k0+peak],loaded_heel_toe=np.mean(dual[loaded]>.08*N[loaded,k]),
             loaded_toe_only=np.mean(phi[loaded,k,0]<1.),loaded_heel_only=np.mean(phi[loaded,k,1]<1.),
             loaded_slip_mm_s=1e3*slip[loaded,k].sum()/N[loaded,k].sum(),
             knee_degrees=np.degrees(np.quantile(q[k0:-1,10+6*k][loaded],[0,.5,1.])))
    force=P[k0:,back]
    support=f[k0:,:,2]>20.
    active=(np.abs(v[k0:-1,35])>.03)
    heel_q=np.linalg.norm(bottom,axis=1)
    dx=heights[-1]
    assert dx>.1
    duration=t[-1]-t[k0]
    leg_sum=N.sum(axis=1)
    score=dict(start_s=t[k0],duration_s=duration,stance=sole,back_contact_N=[min(force),np.mean(force),max(force)],
              min_total_support_N=min(leg_sum),max_support_N=max(leg_sum),single_support_s=np.count_nonzero(support.sum(axis=1)==1)*task.dt,
              peak_speed_m_s=max(v[k0:,35]),mean_speed_m_s=dx*.001/duration,
              rollback_mm=max(np.maximum.accumulate(heights)-heights),distance_mm=dx,cross_slope_mm=across[-1],
              peak_cross_slope_mm=max(abs(across)),potential_gain_J=dx*.001*task.mass*9.81*np.sin(np.radians(task.slope)),
              spin_ratio=R*task.dt*spin[:,1].sum()/(dx*.001),mean_ball_bottom_mm_s=np.mean(heel_q)*1e3,
              active_ball_bottom_p95_mm_s=np.quantile(heel_q[active],.95)*1e3 if np.any(active) else None,
              end_speed_mm_s=1e3*np.linalg.norm(v[-1,35:38]),last_half_mm=1e3*np.ptp(q[-251:,36:38],axis=0),
              movement_force_x_N=np.quantile(fpush[:,0],[0,.5,1]),com_progress_mm=1e3*(base[-1,0]-base[0,0]))
    if save:dump(OUT/(name+'_back.json'),score)
    print(name,'mm',np.round([dx,across[-1],score['rollback_mm']],2),'load N',np.round(score['back_contact_N'],2),
          'feet N',np.round([sole[k]['peak_N'] for k in sole],1),'roll',round(score['spin_ratio'],4),'speed mm/s',round(score['end_speed_mm_s'],3),flush=True)
    return score
if __name__=='__main__':
    for name in sys.argv[1:]:back_report(name)
