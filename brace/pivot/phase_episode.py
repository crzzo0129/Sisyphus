"""Run a single loaded episode with the streaming phase correction and replay it."""
import argparse
from phase_sweep import *
from turn_control import Recorder
from certify import digest

CASES={'heavier':(1.,0.,0.),'mixed':(.5,.10,-2.),'incline':(0.,.25,0.)}

def episode(system,maps,name,offsets,mode='phase'):
    a,sv,obs,response=setup_variant(system,mode,maps)
    dm,ds,dy=offsets
    s=varied(a,dm,ds);m=s.m;d=s.d=mj.MjData(m)
    d.qpos[:],d.qvel[:]=s.x0
    d.qpos[37]+=dy*.001
    sensor=StartupLoad(obs.reference,obs.K)
    live=PhaseRuntime(sensor,maps)
    rec=Recorder(s)
    increments=[]
    for i in range(s.N):
        error=residual(m,d.qpos,d.qvel,s.q[i],s.v[i])
        if mode=='phase':du=live.compensation(d.qpos[7:36],i)
        elif mode=='static':du=sensor.compensation(d.qpos[7:36],i,response.force,response.balance)
        else:du=np.zeros(29)
        increments.append(du)
        target=s.u[i]+du
        d.ctrl[:]=np.clip(target+(s.feed[i]-s.K[i]@error),s.low,s.high)
        s.control(i,sv)
        rec(s,i,True)
        for _ in range(s.k):
            mj.mj_step(m,d)
            rec(s,i,False)
        if np.linalg.norm(error[:3])>.18 or abs(error[35])>.30:break
    rec.report(False)
    rec.save(name)
    dump(OUT/(name+'_landing.json'),dict(cuts=s.cuts,servos=[asdict(c) for c in sv]))
    deltas=np.array(increments)
    if np.any(deltas[:32]):raise RuntimeError('Actuated before estimating')
    if sensor.estimate is not None:
        reference=response.commands(obs.predict(sensor.readings))
        if not np.array_equal(s.u[:i+1]+deltas,reference[:i+1]):
            raise RuntimeError('Different response in streaming and batch modes')
    z=dict(mode=mode,ground_truth_offsets=offsets,estimated=sensor.estimate,
      sample_count=sensor.observed,pre_window_ctrl_sha256=digest(rec.ctrl[:32*s.k]),
      initial_sha256=digest(rec.qpos[0]),rms_increment_rad=np.sqrt(np.mean(deltas**2)),
      largest_increment_rad=np.max(abs(deltas)),duration_s=rec.k*s.dt,
      progress_mm=rec.rep['sphere_mm'][0])
    if sensor.estimate is not None:z['readings_sha256']=digest(sensor.readings)
    dump(OUT/(name+'_observation.json'),z)
    print(name,z,flush=True)
    return rec,z

def audit(system,maps,key,mode,check=True):
    from run_rolling import verify_record
    from run_long import load_case
    from certify import certify
    offsets=CASES[key]
    name='episode_'+key+'_'+mode
    r,meta=episode(system,maps,name,offsets,mode)
    evidence=BASE/'cases'/'phase_episodes.json'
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
    if mode=='phase' and check and z['failures']:raise RuntimeError(z['failures'])
    return meta

def main():
    from run_phase import prepare
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases',nargs='*',default=['mixed'])
    parser.add_argument('--paired',action='store_true',help='include fixed and static controllers on the same initial states')
    args=parser.parse_args()
    if any(k not in CASES for k in args.cases):parser.error('Unknown episode')
    system,maps=prepare()
    for k in args.cases:
        modes=('fixed','static','phase') if args.paired else ('phase',)
        items=[audit(system,maps,k,mode) for mode in modes]
        for field in ('pre_window_ctrl_sha256','initial_sha256'):
            if len(set(row[field] for row in items))!=1:raise RuntimeError('Different initial conditions')
if __name__=='__main__':main()
