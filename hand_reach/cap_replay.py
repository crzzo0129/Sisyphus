"""Independent physics-only audit for the full shoulder-limit grid.

The controller is not imported for decision making. The engine receives the
declared six physical shoulder caps, the initial state and raw servo commands.
Each unique prefix is integrated to the decision instant and then both future
servo sequences branch from the very same solver state. No state outside the
initial condition or the exact branch point is set.
"""
from shoulder_caps import *
from collections import Counter

def trace_step(m,d,labels,A,first,limit,onset):
    dev=np.zeros(5);external=0.;cf=Counter();changes=0;err_cap=0.
    power=np.zeros(29);rms=np.zeros(29);dt=m.opt.timestep
    for j,t in enumerate(A['t']):
        i=j+first
        cap=limit if i>=onset else 25
        if i==onset:physical_cap(m,cap)
        if abs(t-dt*i)>1.e-8 or A['active_cap'][j]!=cap:raise AssertionError('Incorrect cap schedule')
        dev[0]=max(dev[0],float(abs(d.qpos-A['qpos'][j]).max()))
        dev[1]=max(dev[1],float(abs(d.qvel-A['qvel'][j]).max()))
        mj.mj_forward(m,d)
        d.ctrl[:]=A['ctrl'][j]
        mj.mj_step(m,d)
        tau=d.qfrc_actuator[6:35]
        power+=dt*np.maximum(0.,tau*(A['qvel'][j,6:35]+d.qvel[6:35])*.5)
        rms+=dt*tau*tau
        changes+=int(np.any(abs(tau[IDX]-d.actuator_force[IDX])>1.e-7))
        err_cap=max(err_cap,float((abs(tau[IDX])-cap).max()))
        dev[2]=max(dev[2],float(abs(tau-A['tau'][j]).max()))
        dev[3]=max(dev[3],float(abs(forces(m,d,labels,cf)-A['N'][j]).max()))
        dev[4]=max(dev[4],float(abs(d.qfrc_applied).max()),float(abs(d.xfrc_applied).max()))
    return dict(errors=dev.tolist(),physical_overrun_Nm=err_cap,raw_clipped_frames=changes,
        positive_J=power.tolist(),torque_sq_Nm2s=rms.tolist(),steps=len(A['t']))

def check(path,cache,model,labels):
    info=json.loads(path.read_text(encoding='utf8'))
    m=model
    mode=info['schedule'];cap=info['cap_Nm']
    loc=info['prefix'];seed=cap if mode=='full' else 25
    physical_cap(m,25)
    if loc not in cache:
        A,gate,bad,state,why=load_prefix(OUTCAP/loc)
        d=mj.MjData(m)
        d.qpos[:]=A['qpos'][0];d.qvel[:]=A['qvel'][0];d.ctrl[:]=d.qpos[7:36]
        mj.mj_forward(m,d)
        report=trace_step(m,d,labels,A,0,seed,0)
        actual=export(m,d)
        if not np.array_equal(actual,state):raise ArithmeticError('Prefix replay differs '+loc)
        cache[loc]=(report,actual,digest(A['qpos']))
    head,state,qhash=cache[loc]
    first=head['steps']
    if digest(state)!=info['shared_state_sha256']:raise AssertionError('Inconsistent branch state')
    onset=0 if mode=='full' else first if mode=='at_gate' else EVENT_INDEX
    res=dict(name=path.stem,schedule=mode,cap_Nm=cap,prefix=loc,
        prefix_replay=head,branch_state=info['shared_state_sha256'],branches={})
    for key,entry in info['branches'].items():
        file=path.with_name(path.stem+'_'+key+'.npz')
        if info['gate'] and file.is_file():
            physical_cap(m,seed)
            d=mj.MjData(m)
            verify_state(m,d,state)
            with np.load(file) as source:
                back={k:source[k] for k in FIELDS}
            tail=trace_step(m,d,labels,back,first,cap,onset)
            if abs((first+tail['steps'])*m.opt.timestep-entry['t_end'])>1.e-8:
                raise AssertionError('Unexpected suffix length')
        elif not info['gate']:
            tail=dict(errors=[0.]*5,physical_overrun_Nm=0.,steps=0,raw_clipped_frames=0)
            if qhash!=entry['state_hash']:raise ValueError('Missing a nonempty branch log')
        else:raise FileNotFoundError(file)
        res['branches'][key]=tail
    dev=max(max(row['errors']) for row in [head,*res['branches'].values()])
    over=max(row['physical_overrun_Nm'] for row in [head,*res['branches'].values()])
    res['max_abs_error']=dev;res['max_overrun_Nm']=over
    res['ok']=bool(max(dev,over)<1.e-7)
    out=OUTCAP/'checks';out.mkdir(exist_ok=True)
    (out/path.name).write_text(json.dumps(res,indent=2),encoding='utf8')
    print(path.stem,dev,over,'OK' if res['ok'] else 'FAIL',flush=True)
    return res

def audit(pattern):
    m=mj.MjModel.from_xml_path(str(ROOT_OUT/(DEFAULTS[1]+'.xml')))
    gm=json.loads((ROOT_OUT/(DEFAULTS[1]+'.json')).read_text(encoding='utf8'))
    labels=terrain.contact_labels(m,terrain.Surface(terrain.Grade(**gm['grade'])))
    cache={}
    for path in sorted(OUTCAP.glob(pattern+'_c??.json')):
        check(path,cache,m,labels)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('pattern',nargs='?',default='*')
    audit(ap.parse_args().pattern)
