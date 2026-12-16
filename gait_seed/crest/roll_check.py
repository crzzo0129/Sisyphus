"""Whole-run rolling momentum and a free-sphere coast ablation.

Recompute rolling momentum on a curved surface. For tangent T_i, the
discrete basis term is m v_{i+1} dot (T_{i+1}-T_i) / dt. Ball-only tests
start at the measured last contact release, for identification only.
"""
from verify import open_case
from summit import *
import argparse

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
    for label in ('gravity_loaded','upper_straight','round','plateau','free_coast'):
        if label=='free_coast':
            i=round(out['first_full_release_s']/dt);j=N
        else:
            if label not in log['windows']:continue
            times=log['windows'][label];i=round(times['start']/dt);j=min(round(times['end']/dt),N)
        h=slice(i,j)
        total=q_net[h,:2].sum(axis=1)
        from_moment=q_rot[h,:2].sum(axis=1)
        table['windows'][label]=dict(begin_s=t[i],end_s=t[j],speed_m_s=float(vt[h].mean()),
            max_turning_N=float(abs(turning[h]).max()),net_turning_Ns=float(turning[h].sum()*dt),
            mean_gravity_N=float(gravity[h].mean()),mean_floor_N=float(q_net[h,2].mean()),
            mean_direct_N=float(q_direct[h,:2].sum(axis=1).mean()),mean_moment_Nm=float(from_moment.mean()*R),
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

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('names',nargs='+')
    for name in p.parse_args().names:inspect_rolling(name)
