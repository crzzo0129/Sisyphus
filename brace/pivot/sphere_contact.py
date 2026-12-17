"""Ground-pair setup and every-substep audits. The controller stays frozen."""
from scene import *
import copy

def shoulder_clearance(s,adjustments):
    """Add short right-arm target changes without changing the state reference."""
    if not adjustments:return s
    from margin import pulse
    du=np.zeros_like(s.u)
    for j,center,width,amplitude in adjustments:
        if not 22<=j<29 or width<=0.:raise ValueError('Expected a right-arm pulse')
        du[:,j]+=amplitude*pulse(s.tim,center,width)
    s.u=s.u+du
    return s

def contact_model(base,tau=.018,impedance=(.94,.98,.00004),dt=.002):
    """Replace only the plant, keeping the initial state and 50 Hz controller."""
    s=copy.copy(base)
    s.task=replace(base.task,ball_tau=tau,ball_impedance=tuple(impedance),dt=dt)
    s.m,s.d,s.geoms=make_turn(s.task,True)
    s.fd=mj.MjData(s.m)
    s.dt=dt
    s.k=round(s.step/dt)
    assert abs(s.k*dt-s.step)<1e-12
    j=s.m.pair('ball + floor').id
    assert np.array_equal(s.m.pair_solref[j],[tau,1.])
    assert np.allclose(s.m.pair_solimp[j,:3],impedance,rtol=1e-10,atol=1e-15)
    assert not np.any(s.m.pair_solreffriction[j])
    return s

def max_interval(f):
    x=np.diff(np.r_[0,np.asarray(f,dtype=int),0])
    return int(np.max(np.flatnonzero(x<0)-np.flatnonzero(x>0),initial=0))

def contact_stats(force,gap,dt):
    low=force<10.
    detached=force<=1e-7
    return dict(samples=len(force),interval_ms=dt*1e3,
         min_N=force.min(),mean_N=force.mean(),max_N=force.max(),sd_N=force.std(),
         q01_N=np.quantile(force,.01),q99_N=np.quantile(force,.99),
         below_10N=int(low.sum()),longest_below_10N_ms=max_interval(low)*dt*1e3,
         unloaded=int(detached.sum()),longest_unloaded_ms=max_interval(detached)*dt*1e3,
         maximum_gap_um=gap.max()*1e6,minimum_gap_um=gap.min()*1e6,
         positive_gap_samples=int(np.count_nonzero(gap>1e-12)),
         accepted=bool(not np.any(low) and gap.max()<=1e-12))

def ground_report(name,task,m,q,v,ground,save=True):
    j=m.pair('ball + floor').id
    # Contact forces at k are evaluated before q[k] is advanced to q[k+1].
    gap=q[:,38]-R
    z=contact_stats(ground[:,0],gap[:-1],task.dt)
    rot=Rotation.from_quat(q[:-1,[40,41,42,39]]).apply(v[:-1,38:41])
    residual=v[:-1,35:37]+R*np.column_stack((-rot[:,1],rot[:,0]))
    slip=np.linalg.norm(residual,axis=1)
    z.update(solref=m.pair_solref[j],solimp=m.pair_solimp[j],
         solreffriction=m.pair_solreffriction[j],friction=m.pair_friction[j],
         final_gap_um=gap[-1]*1e6,max_tangential_N=np.linalg.norm(ground[:,1:3],axis=1).max(),
         max_rolling_Nm=np.linalg.norm(ground[:,4:6],axis=1).max(),
         slip_peak_mm_s=slip.max()*1e3,slip_p95_mm_s=np.quantile(slip,.95)*1e3,
         cumulative_slip_mm=slip.sum()*task.dt*1e3)
    if gap[-1]>1e-12:z['accepted']=False
    landing=OUT/(name+'_landing.json')
    if landing.exists():
        bounds=np.r_[0,json.loads(landing.read_text(encoding='utf8'))['cuts']]*round(task.tick/task.dt)
        z['phases']=[dict(start_s=i*task.dt,end_s=k*task.dt,**contact_stats(ground[i:k,0],gap[i:k],task.dt))
                     for i,k in zip(bounds[:-1],bounds[1:]) if i<k and k<=len(ground)]
    if save:
        np.savez_compressed(OUT/(name+'_ground.npz'),ground=ground,gap=gap,slip_velocity=residual,dt=task.dt)
        dump(OUT/(name+'_ground.json'),z)
    print(name,'ground N',np.round([z['min_N'],z['max_N']],3),'samples <10 N',z['below_10N'],
          'gap um',np.round([z['minimum_gap_um'],z['maximum_gap_um']],3),flush=True)
    return z
