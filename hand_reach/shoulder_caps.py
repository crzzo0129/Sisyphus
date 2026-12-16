"""Predefined bilateral shoulder-torque grid for identical-state branches.

This script creates no external forces. Six scalar joint actuator limits are
assigned to the MuJoCo plant. The inverse dynamics controller reserves the
same 6% planning headroom as the nominal experiment. Every case uses the
unmodified plateau gait and load detector, with no per-cap tuning.
"""
from replay_grade import *
from bridge_seed import export,verify_state

CAPS=(25,22,19,16,13,10,7)
SCHEDULES=('full','at_gate','prepared')
DEFAULTS=('grade_hands_15','ramp_chest_15b')
OUTCAP=HERE/'outputs'/'caps'
IDX=np.array([15,16,17,22,23,24])
LIMITS=dict(max_y_m=.1,max_rollback_m=.02,no_other_above_N=1.e-5,
    min_contact_N=10.,min_foot_N=10.,min_ground_N=10.,qmargin_rad=-1.e-6,
    end_vx_mps=.01,end_vy_mps=.02,min_post_gate_m=1.40)
FIELDS=dict(t=0,qpos=43,qvel=41,ctrl=29,tau=29,N=7,qmargin=0,viol=0,active_cap=0)
EVENT_INDEX=round(28.52/.002)

def digest(x):
    return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()

def robot(name):
    p,c,plan,grade,config=parameters(name)
    r,xml,o,_=setup(plan,grade,p,config)
    for i in IDX:
        assert 'shoulder' in r.m.joint(i+1).name
        assert r.m.jnt_actfrclimited[i+1]
        assert np.allclose(r.m.jnt_actfrcrange[i+1],[-25.,25.])
    return r,o,p,c,xml

def plan_cap(ctl,cap):
    ctl.tmin[IDX]=-.94*cap
    ctl.tmax[IDX]=.94*cap

def physical_cap(m,cap):
    m.jnt_actfrcrange[1+IDX,0]=-cap
    m.jnt_actfrcrange[1+IDX,1]=cap

def allocate(n):
    return {k:np.zeros((n,count)) if count else np.zeros(n) for k,count in FIELDS.items()}

def cutoff(r,R,j):
    q=R['qpos'][j]
    reason=None
    if abs(q[37])>.2:reason='lateral escape'
    if R['qmargin'][j]<-.006:reason='joint limit'
    if q[2]<.50:reason='low pelvis'
    if abs(R['qvel'][j]).max()>35.:reason='velocity divergence'
    if not np.isfinite(q).all():reason='not finite'
    return reason

def step(r,R,j,i,ctl,cap,bad):
    m=r.m;d=r.d
    t=i*r.scene.dt
    mj.mj_forward(m,d)
    d.ctrl[:]=r.action(t) if ctl is None else ctl.action(d,t)
    c=r.ctl if ctl is None else ctl.ctl
    R['t'][j]=t;R['qpos'][j]=d.qpos;R['qvel'][j]=d.qvel;R['ctrl'][j]=d.ctrl
    q=d.qpos[7:36]
    R['qmargin'][j]=np.minimum(q-m.jnt_range[1:30,0],m.jnt_range[1:30,1]-q).min()
    R['viol'][j]=c.log['viol']
    R['active_cap'][j]=cap
    mj.mj_step(m,d)
    R['N'][j]=forces(m,d,r.labels,bad)
    R['tau'][j]=d.qfrc_actuator[6:35]
    if abs(R['tau'][j,IDX]).max()>cap+1.e-6:raise AssertionError('Motor force cap not enforced')
    if np.any(d.xfrc_applied) or np.any(d.qfrc_applied):raise AssertionError('Unexpected applied force')
    if not np.array_equal(m.opt.gravity,r.world_gravity):raise AssertionError('Gravity changed')
    return cutoff(r,R,j)

def combine(prefix,suffix):
    return {k:np.concatenate([prefix[k],suffix[k]]) for k in prefix}
def truncate(A,last):
    return {k:v[:last] for k,v in A.items()}

def evaluate(A,gate,schedule,cap,mode,reason,scene,bad,branch_hash):
    dt=scene.dt
    t=A['t'];n=A['N'];q=A['qpos'];v=A['qvel'];u=A['tau']
    trigger=gate.get('trigger_s',np.nan)
    trigger_ix=int(round(trigger/dt)) if np.isfinite(trigger) else len(t)-1
    finish=reason=='complete'
    end=float(t[-1]+dt)
    tail=t>=end-.50
    late=t>=28.52
    x=q[:,36]-q[0,36]
    contact=n[:,:3].sum(axis=1);foot=n[:,3:5].sum(axis=1)
    elapsed=np.flatnonzero(A['active_cap']<24.99)
    onset=float(t[elapsed[0]]) if elapsed.size else None
    post_gate=float(x[-1]-x[min(len(t)-1,trigger_ix)])
    y=float(abs(q[:,37]).max());rollback=float((np.maximum.accumulate(x)-x).max())
    vmax=float(abs(v[tail,35]).max());vy=float(abs(v[tail,36]).max())
    arm_max=abs(u[:,IDX]).max(axis=1)
    after=t>=trigger
    late=t>=28.52
    cruise=late&(t<34.60)
    witness=contact<10.
    low_t=np.flatnonzero(witness)
    dpeak=float((abs(u[:,IDX])-A['active_cap'][:,None]).max())
    r=dict(mode=mode,schedule=schedule,cap=int(cap),reason=reason,t_end=end,complete=finish,
        trigger=gate,onset_s=onset,branch_state_hash=branch_hash,
        x_m=float(x[-1]),post_gate_x_m=post_gate,max_y_m=y,max_rollback_m=rollback,
        end_vx_mps=vmax,end_vy_mps=vy,peak_shoulder_Nm=float(arm_max.max()),
        post_gate_peak_Nm=float(arm_max[after].max()) if after.any() else None,
        cruise_peak_Nm=float(arm_max[cruise].max()) if cruise.any() else None,
        cruise_norm_rms_Nm=float(np.sqrt(np.mean(np.sum(u[cruise][:,IDX]**2,axis=1)))) if cruise.any() else None,
        cruise_chest_pct=float(100*n[cruise,2].sum()/max(contact[cruise].sum(),1.e-9)) if cruise.any() else None,
        near_cap_ms=float(dt*1.e3*np.sum(arm_max>=A['active_cap']*.93)),
        max_cap_overrun_Nm=max(0.,dpeak),
        min_contact_N=float(contact.min()),min_foot_N=float(foot.min()),min_ground_N=float(n[:,5].min()),
        below10_ms=float(1000.*dt*witness.sum()),max_gap_ms=float(longest(witness)*1000.*dt),
        first_gap_s=float(t[low_t[0]]) if low_t.size else None,
        peak_other_N=float(n[:,6].max()),other_pairs=dict(bad),
        qmargin_rad=float(A['qmargin'].min()),qp_ineq_max=float(A['viol'].max()),
        state_hash=digest(q))
    L=LIMITS
    tests=dict(complete=finish,has_gate=bool(gate),progress=post_gate>=L['min_post_gate_m'],
        lateral=y<=L['max_y_m'],rollback=rollback<=L['max_rollback_m'],
        no_other=r['peak_other_N']<=L['no_other_above_N'],
        limits=r['qmargin_rad']>=L['qmargin_rad'] and dpeak<=1.e-6,
        hold=vmax<=L['end_vx_mps'] and vy<=L['end_vy_mps'],
        support=r['min_foot_N']>=L['min_foot_N'] and r['min_ground_N']>=L['min_ground_N'],
        contact=r['min_contact_N']>=L['min_contact_N'])
    r['task']=bool(all(v for k,v in tests.items() if k not in ('support','contact')))
    r['strict']=bool(all(tests.values()))
    r['failed_checks']=[k for k,v in tests.items() if not bool(v)]
    return r

def prefix(r,ctlcap,c,p):
    # One integration up to the common decision, shared by both actions.
    m,d=r.m,r.d
    physical_cap(m,ctlcap);plan_cap(r.ctl,ctlcap)
    dt=r.scene.dt;steps=round(p.duration/dt)
    A=allocate(steps);bad=Counter();gate=Gate(r,c);flow=LoadEstimator(r)
    failure=None;done=0
    for i in range(steps):
        try:failure=step(r,A,i,i,None,ctlcap,bad)
        except (RuntimeError,ValueError,np.linalg.LinAlgError) as exc:
            failure='QP '+repr(exc);break
        done=i+1
        if failure:break
        if gate.update(done*dt,flow.measure(d,A['qpos'][i,36:39])):break
    return truncate(A,done),gate.log,bad,export(m,d),failure

def store_prefix(path,A,gate,bad,state,failure):
    np.savez_compressed(path,**A,state=state,
        gate_json=json.dumps(gate),bad_json=json.dumps(dict(bad)),failure_json=json.dumps(failure))

def load_prefix(path):
    with np.load(path) as z:
        A={k:z[k] for k in FIELDS}
        return A,json.loads(str(z['gate_json'])),Counter(json.loads(str(z['bad_json']))),z['state'],json.loads(str(z['failure_json']))

def make_seed():
    OUTCAP.mkdir(exist_ok=True)
    r,o,p,c,_=robot(DEFAULTS[1])
    out=prefix(r,25,c,p)
    A,gate,bad,state,failure=out
    if failure or not gate:raise RuntimeError('Nominal prefix failed')
    with np.load(ROOT_OUT/(DEFAULTS[1]+'.npz')) as actual:
        err={k:float(abs(A[k]-actual[k][:len(A[k])]).max()) for k in ('qpos','qvel','ctrl','N','tau')}
        assert max(err.values())<1e-7,err
    store_prefix(OUTCAP/'common25.npz',*out)
    print('common gate',gate,'peak errors',err,'state hash',digest(state),flush=True)

def run_cap(schedule,cap,retain=False):
    if schedule not in SCHEDULES or cap not in CAPS:raise ValueError((schedule,cap))
    OUTCAP.mkdir(exist_ok=True)
    base=OUTCAP/(schedule+'_c%02d'%cap)
    r,o,p,c,xml=robot(DEFAULTS[1])
    seedcap=cap if schedule=='full' else 25
    if seedcap==25:
        if not (OUTCAP/'common25.npz').is_file():make_seed()
        front,gate,bad0,state,why=load_prefix(OUTCAP/'common25.npz')
        reference_prefix='common25.npz'
    else:
        front,gate,bad0,state,why=prefix(r,cap,c,p)
        reference_prefix=base.name+'_prefix.npz'
        store_prefix(OUTCAP/reference_prefix,front,gate,bad0,state,why)
    branch_hash=digest(state)
    dt=r.scene.dt
    start=len(front['t'])
    steps=round(p.duration/dt)
    modes={}
    onset=0 if schedule=='full' else start if schedule=='at_gate' else EVENT_INDEX
    for mode,src in zip(('hands','hybrid'),DEFAULTS):
        p,c,plan,grade,config=parameters(src)
        assert world_xml(r.scene,o,p,r.surface)==xml
        bad=bad0.copy()
        if not gate or why:
            A=front;reason=why or 'no gate'
        else:
            physical_cap(r.m,seedcap)
            verify_state(r.m,r.d,state)
            p=replace(p,cycles=float(gate['cycle']),switch=gate['trigger_s'])
            local=Local(r,o,p,c)
            back=allocate(steps-start)
            reason='complete';done=0
            for i in range(start,steps):
                if i==max(onset,start):
                    physical_cap(r.m,cap);plan_cap(local.ctl,cap)
                try:failure=step(r,back,i-start,i,local,cap if i>=onset else 25,bad)
                except (RuntimeError,ValueError,np.linalg.LinAlgError) as exc:
                    reason='QP '+repr(exc);break
                done=i-start+1
                if failure:
                    reason=failure;break
            back=truncate(back,done)
            A=combine(front,back)
            if retain:np.savez_compressed(str(base)+'_'+mode+'.npz',**back)
        z=evaluate(A,gate,schedule,cap,mode,reason,r.scene,bad,branch_hash)
        if cap==25 and z['complete']:
            old=ROOT_OUT/(src+'.npz')
            if old.exists():
                with np.load(old) as ref:
                    z['baseline_err']={k:float(abs(A[k]-ref[k]).max()) for k in ('qpos','qvel','ctrl','N','tau')}
                assert max(z['baseline_err'].values())<1.e-6,z['baseline_err']
        modes[mode]=z
        print(schedule,cap,mode,'strict',z['strict'],'task',z['task'],'t',round(z['t_end'],3),
            'x',round(z['x_m'],3),'min combined N',round(z['min_contact_N'],3),'q',round(z['qmargin_rad'],4),
            'peak',round(z['peak_shoulder_Nm'],3),'post',z['post_gate_peak_Nm'],z['failed_checks'],flush=True)
    packet=dict(schedule=schedule,cap_Nm=cap,physical_scale=1.,qp_headroom=.06,
        shoulder_joint_ids=(1+IDX).tolist(),initial_model_sha256=hashlib.sha256(xml.encode('utf8')).hexdigest(),
        prefix=reference_prefix,gate=gate,shared_state_sha256=branch_hash,
        thresholds=LIMITS,source=list(DEFAULTS),branches=modes)
    base.with_suffix('.json').write_text(json.dumps(packet,indent=2,allow_nan=False),encoding='utf8')
    return packet

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('schedule',choices=list(SCHEDULES)+['seed','all'])
    ap.add_argument('caps',type=int,nargs='*')
    ap.add_argument('--retain',action='store_true')
    ap.add_argument('--skip-existing',action='store_true')
    args=ap.parse_args()
    if args.schedule=='seed':make_seed()
    else:
        for task in SCHEDULES if args.schedule=='all' else [args.schedule]:
            for cap in args.caps or CAPS:
                if args.skip_existing and (OUTCAP/(task+'_c%02d.json'%cap)).is_file():continue
                run_cap(task,cap,args.retain)
