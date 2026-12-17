"""Run an unbroken high-load motion and replay every 2 ms motor command."""
import argparse
from phase_episode import *
from extended_response import ExtendedRuntime,ExtendedTargets
from run_extended import review,challenge

def offsets_for(key):
    if key=='load':return (1.,.15,-1.)
    if key=='edge':return review()[2]
    if key.startswith('case'):
        j=int(key[4:])
        if 0<=j<len(challenge()):return challenge()[j]
    raise ValueError(key)

def streaming(system,maps,name,offsets):
    base,sv,obs,_=setup_variant(system,'phase',maps)
    dm,ds,dy=offsets
    # Only the test harness receives true offsets. Use the same reference
    # targets, the same gain table and the same observer for every condition.
    policy=ExtendedTargets(base.u,base.K,maps)
    sensor=StartupLoad(obs.reference,obs.K)
    live=ExtendedRuntime(sensor,policy)
    s=varied(base,dm,ds)
    m=s.m;d=s.d=mj.MjData(m)
    d.qpos[:],d.qvel[:]=s.x0
    d.qpos[37]+=dy*.001
    rec=Recorder(s)
    targets=[]
    for i in range(s.N):
        e=residual(m,d.qpos,d.qvel,s.q[i],s.v[i])
        command=live.command(d.qpos[7:36],i)
        targets.append(command)
        d.ctrl[:]=np.clip(command+(s.feed[i]-s.K[i]@e),s.low,s.high)
        s.control(i,sv)
        rec(s,i,True)
        for _ in range(s.k):
            mj.mj_step(m,d)
            rec(s,i,False)
        if np.linalg.norm(e[:3])>.18 or abs(e[35])>.30:break
    rec.report(False)
    rec.save(name)
    dump(OUT/(name+'_landing.json'),dict(cuts=s.cuts,servos=[asdict(c) for c in sv]))
    targets=np.asarray(targets)
    if sensor.observed!=32:raise RuntimeError('Incomplete observation window')
    if not np.array_equal(s.u[:32],targets[:32]):raise RuntimeError('Early compensation')
    if not np.array_equal(targets,policy.commands(obs.predict(sensor.readings))[:i+1]):
        raise RuntimeError('Estimate or target drift')
    z=dict(mode='extended',ground_truth_offsets=offsets,estimated=sensor.estimate,
        sample_count=sensor.observed,pre_window_ctrl_sha256=digest(rec.ctrl[:32*s.k]),
        initial_sha256=digest(rec.qpos[0]),readings_sha256=digest(sensor.readings),
        rms_increment_rad=np.sqrt(np.mean((targets-s.u[:i+1])**2)),
        largest_increment_rad=np.max(abs(targets-s.u[:i+1])),
        duration_s=rec.k*s.dt,progress_mm=rec.rep['sphere_mm'][0])
    dump(OUT/(name+'_observation.json'),z)
    print(name,z,flush=True)
    return rec,z

def verify(system,maps,key,mode):
    from run_rolling import verify_record
    from run_long import load_case
    from certify import certify
    offsets=offsets_for(key)
    name='high_'+key+'_'+mode
    if mode=='extended':r,meta=streaming(system,maps,name,offsets)
    else:r,meta=episode(system,maps,name,offsets,mode)
    evidence=BASE/'cases'/'extended_episodes.json'
    saved=json.loads(evidence.read_text(encoding='utf8')) if evidence.exists() else {}
    ref=saved.get(name,{}).get('sha256',{})
    if r.k==r.s.N*r.s.k:
        z=verify_record(r,name,dict(reference_sha256=ref),load_case('long30'),geometry=True)
    else:
        z=certify(name,geometry=False)
        z['failures']=['tracking']
        z['simulation']=r.rep
        z['digest_match']={k:z['sha256'][k]==v for k,v in ref.items()}
        dump(OUT/(name+'_verified.json'),z)
    if ref and not all(z['digest_match'].values()):raise RuntimeError('Trajectory digest mismatch')
    if z['external'] or z['replay_max_q_err']>1e-9 or z['replay_max_v_err']>1e-8 or z['replay_max_force_err']>1e-6:
        raise RuntimeError('Replay or external force mismatch')
    if key in ('load','edge') and mode=='extended' and z['failures']:raise RuntimeError(z['failures'])
    return meta

def main():
    from run_phase import prepare
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('keys',nargs='*',default=['load'])
    parser.add_argument('--paired',action='store_true',help='replay the previous phase controller first')
    options=parser.parse_args()
    system,maps=prepare()
    for key in options.keys:
        rows=[verify(system,maps,key,k) for k in (('phase','extended') if options.paired else ('extended',))]
        for field in ('initial_sha256','pre_window_ctrl_sha256','readings_sha256'):
            if len(set(row[field] for row in rows))!=1:raise RuntimeError('Different initial conditions or estimator input')
if __name__=='__main__':main()
