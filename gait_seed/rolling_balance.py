"""Resolve palm thrust and moment into the uphill rolling coordinate.

Works only on the constant upper plane. The momentum audit itself does not
impose sticking, suppress spin or assume the robot is in static equilibrium.
It needs wrenches captured by ball_power.ledger on an uninterrupted replay.
"""
import argparse,json
import numpy as np
from scene import OUT

def axis_y(q):
    # y row of rotation, for local MuJoCo angular vectors and torques.
    w,x,y,z=q.T
    return np.column_stack((2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)))

def run(name,save=True):
    read=lambda s:json.loads((OUT/(name+s+'.json')).read_text(encoding='utf8'))
    meta=read('');grade=meta['grade'];cfg=meta['scene'];gait=meta['gait']
    loaded=read('_energy');balance=read('_balance')
    data=np.load(OUT/(name+'.npz'))
    ledger=np.load(OUT/(name+'_energy.npz'))
    q=data['qpos'];v=data['qvel'];t=data['t'];force=data['F']
    W=ledger['wrenches'];power=ledger['sphere_power']
    assert len(t)==loaded['frames']==len(W)
    assert np.array_equal(t,ledger['t'])
    assert list(ledger['groups'])==['left_palm','right_palm','floor','unintended']
    mass=cfg['mass'];R=cfg['R'];I=mass*cfg['kappa']*R**2
    dt=cfg['dt'];g=np.linalg.norm(meta['gravity']);m=balance['robot_mass_kg']
    delta=np.deg2rad(grade['final_deg']-grade['initial_deg'])
    theta=np.deg2rad(grade['final_deg'])
    tangent=np.array([np.cos(delta),0.,np.sin(delta)])
    normal=np.array([-np.sin(delta),0.,np.cos(delta)])
    gravity=mass*g*np.sin(theta)
    y=axis_y(q[:,39:43])
    speed=v[:,35:38]@tangent
    omega_y=np.einsum('ni,ni->n',y,v[:,38:41])
    impulse=mass*speed+(I/R)*omega_y
    projected=W[:,:,:3]@tangent
    equivalent=np.einsum('nki,ni->nk',W[:,:,3:],y)/R
    Q=projected+equivalent
    dP=np.diff(impulse)/dt
    residual=Q[:-1].sum(axis=1)-gravity-dP
    foot=force[:,:2].sum(axis=1)
    ball_up=W[:,:2,:3].sum(axis=1)@normal
    hand=Q[:,:2].sum(axis=1)
    footx,footn=foot@tangent,foot@normal
    foot_mag=np.hypot(footx,foot[:,1])
    load=data['pad_N'].sum(axis=2)
    transfer_error=abs(force[:,2:]+W[:,:2,:3]).max()
    if transfer_error>1.e-6:raise AssertionError('Mismatched palm force and sphere wrench.')
    period=2.*gait['step_t']
    brake=gait['start']+period*gait['stop_cycle']
    first=brake
    threshold=grade['start']+grade['length']+.20
    upper=t[np.flatnonzero(data['station']>threshold)[0]]
    windows={}
    if 'pause' in meta:
        pause=meta['pause']
        first=gait['start']+period*pause['first_cycles']
        restart=first+period*pause['hold_cycles']
        windows['intermediate_hold']=(first+gait['ramp']+1.,restart-.05)
        windows['restart']=(restart,restart+gait['ramp'])
        windows['second_walk']=(restart+period,brake)
    complete_cycles=int(np.floor((first-upper)/period))
    if complete_cycles<1:raise ValueError('No complete cycle on upper plane.')
    windows['first_walk']=(first-period*complete_cycles,first)
    windows['final_hold']=(brake+gait['ramp']+1.,float(t[-1]))
    # Idealized comparator. Ignore all lateral forces, yaw moments and fore/aft
    # weight transfer, prescribe a purely axial push through the sphere center.
    pure_no_drag=(1.+mass/m)*np.tan(theta)
    pure_with_drag=pure_no_drag+(mass/m)*cfg['rolling']/R
    report=dict(trace=name,ball_mass_kg=mass,robot_mass_kg=m,grade_deg=grade['final_deg'],
        gravity_downslope_N=gravity,ideal_axial_mu_no_drag=pure_no_drag,
        ideal_axial_mu_with_rolling=pure_with_drag,palm_wrench_crosscheck_max_N=float(transfer_error),
        definition='Q = F_t + M_y/R, using world y and the true upper-plane tangent. Momentum is m*v_t + I*omega_y/R. The ideal axial comparator is steady state with no off-axis forces or moments. Aggregate foot force ratios do not guarantee each foot or pressure element remains inside its friction bound.',
        windows={})
    for label,(a,b) in windows.items():
        i,j=round(a/dt),round(b/dt)
        if i>=j or j>=len(t):raise ValueError((a,b))
        sl=slice(i,j)
        if data['station'][i]<threshold-1.e-6:raise ValueError('Robot has not left the transition.')
        if np.max(np.abs(data['grade_ball'][sl]-grade['final_deg']))>1.e-6:
            raise ValueError('The sphere must remain on the upper plane.')
        avg=lambda x:float(np.mean(x[sl]))
        share=avg(equivalent[:,:2].sum(axis=1))/avg(hand)
        peak=float(abs(residual[sl]).max())
        if peak>1.e-6:raise AssertionError(('Rolling momentum mismatch',peak))
        report['windows'][label]=dict(start_s=t[i],end_s=t[j],distance_m=float((q[j,36:39]-q[i,36:39])@tangent),
            mean_center_speed_m_s=avg(speed),mean_abs_rolling_mismatch_mm_s=1e3*avg(abs(speed-R*omega_y)),
            mean_palm_tangent_N=avg(projected[:,:2].sum(axis=1)),mean_palm_lift_N=avg(ball_up),
            mean_palm_moment_Nm=R*avg(equivalent[:,:2].sum(axis=1)),
            mean_palm_moment_equivalent_N=avg(equivalent[:,:2].sum(axis=1)),mean_palm_total_drive_N=avg(hand),
            fraction_drive_from_moment=share,mean_floor_rolling_effect_N=avg(Q[:,2]),
            mean_extra_effect_N=avg(Q[:,3]),mean_momentum_rate_N=float((impulse[j]-impulse[i])/(t[j]-t[i])),
            peak_momentum_residual_N=peak,mean_foot_upslope_N=avg(footx),mean_foot_normal_N=avg(footn),
            mean_foot_axial_ratio=avg(footx)/avg(footn),mean_foot_norm_ratio=avg(foot_mag)/avg(footn),
            fraction_of_mu_by_mean_force=avg(footx)/avg(footn)/cfg['mu_sole'],
            min_stronger_hand_N=float(load[sl].max(axis=1).min()),
            mean_sphere_palm_power_W=avg(power[:,:2].sum(axis=1)),
            work_on_sphere_from_palms_J=dt*float(np.sum(power[sl,:2])),
            work_on_sphere_from_floor_J=dt*float(np.sum(power[sl,2])))
    if save:(OUT/(name+'_rolling.json')).write_text(json.dumps(report,indent=2),encoding='utf8')
    return report

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('names',nargs='+')
    for name in ap.parse_args().names:
        out=run(name)
        for k,a in out['windows'].items():
            print(name,k,*[round(a[key],5) for key in ('mean_palm_tangent_N','mean_palm_moment_equivalent_N',
                'mean_palm_total_drive_N','mean_floor_rolling_effect_N','mean_foot_axial_ratio',
                'peak_momentum_residual_N')])
