"""Record a complete perturbed rollout using the minimal streaming estimator."""
from adapt_motion import *
from turn_control import Recorder
from online_load import StartupLoad
from certify import digest

def run_episode(base,sv,observer,response,name,offsets=(.25,0.,0.),enabled=True):
    dm,ds,dy=offsets
    plant=varied(base,dm,ds)
    m=plant.m;d=plant.d=mj.MjData(m)
    d.qpos[:],d.qvel[:]=plant.x0
    d.qpos[37]+=dy*.001
    live=StartupLoad(observer.reference,observer.K)
    rec=Recorder(plant)
    corrections=[]
    for i in range(plant.N):
        e=residual(m,d.qpos,d.qvel,plant.q[i],plant.v[i])
        delta=live.compensation(d.qpos[7:36],i,response.force,response.balance) if enabled else np.zeros(29)
        corrections.append(delta)
        target=plant.u[i]+delta
        d.ctrl[:]=np.clip(target+(plant.feed[i]-plant.K[i]@e),plant.low,plant.high)
        plant.control(i,sv)
        rec(plant,i,True)
        for _ in range(plant.k):
            mj.mj_step(m,d)
            rec(plant,i,False)
        if np.linalg.norm(e[:3])>.18 or abs(e[35])>.3:break
    rec.report(False)
    rec.save(name)
    dump(OUT/(name+'_landing.json'),dict(cuts=plant.cuts,servos=[asdict(c) for c in sv]))
    delta=np.asarray(corrections)
    if np.any(delta[:32]):raise ValueError('Unexpected command change before observation')
    meta=dict(ground_truth_offsets=offsets,uses_estimate=enabled,estimated=live.estimate,
        sample_count=live.observed,pre_window_ctrl_sha256=digest(rec.ctrl[:32*plant.k]),
        initial_sha256=digest(rec.qpos[0]),rms_motor_delta=np.sqrt(np.mean(delta**2)),
        maximum_abs_motor_delta=np.max(abs(delta)),duration_s=rec.k*plant.dt,
        progress_mm=rec.rep['sphere_mm'][0])
    if enabled:
        meta['readings_sha256']=digest(live.readings)
        meta['consistency']=np.max(abs(observer.predict(live.readings)-live.estimate))
    dump(OUT/(name+'_observation.json'),meta)
    print(name,meta,flush=True)
    return rec,meta

def compare(offsets=(.25,0.,0.),prefix='extra_mass'):
    from run_observed import setup_observed
    from run_rolling import verify_record
    from run_long import load_case
    from certify import certify
    base,sv,observer,response=setup_observed()
    case=load_case('long30')
    evidence=Path(__file__).resolve().parent/'cases'/'extra_mass_summary.json'
    reference=json.loads(evidence.read_text(encoding='utf8')) if evidence.exists() else {}
    info=[]
    for enabled in (False,True):
        name=prefix+('_active' if enabled else '_fixed')
        r,z=run_episode(base,sv,observer,response,name,offsets,enabled)
        info.append(z)
        saved=reference.get(name,{})
        if saved and list(offsets)!=saved['observation']['ground_truth_offsets']:saved={}
        ref=saved.get('sha256',{})
        if r.k==r.s.N*r.s.k:
            report=verify_record(r,name,dict(reference_sha256=ref),case,geometry=True)
            if enabled and report['failures']:raise RuntimeError(report['failures'])
        else:
            report=certify(name,geometry=False)
            report['failures']=['tracking']
            report['simulation']=r.rep
            report['digest_match']={k:report['sha256'][k]==v for k,v in ref.items()}
            dump(OUT/(name+'_verified.json'),report)
            if enabled:raise RuntimeError('Adaptive motion failed to finish')
        if ref and not all(report['digest_match'].values()):raise RuntimeError('Trace hash mismatch')
        if report['external'] or report['replay_max_q_err']>1e-9 or report['replay_max_v_err']>1e-8 or report['replay_max_force_err']>1e-6:
            raise RuntimeError('Replay mismatch or applied external loads')
        del r
    assert info[0]['pre_window_ctrl_sha256']==info[1]['pre_window_ctrl_sha256']
    assert info[0]['initial_sha256']==info[1]['initial_sha256']
    return info
if __name__=='__main__':compare()
