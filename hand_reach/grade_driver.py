"""Causal hand-to-chest handover on one physical ramp and one moving stone."""
from grade_motion import *

@dataclass(frozen=True)
class Rule:
    push:float=80.
    slope:float=14.94
    confirm:float=.22
    lead:float=.35
    terminal:bool=True
    disable:bool=False
    load_min:float=32.
    yaw_mix:float=10.
    mu_diag:float=.58
    ball_wn:float=6.
    lateral_wn:float=5.
    knee_min:float=.16
    lift:float=0.
    lateral_cost:float=0.
    capture:float=0.
    capture_v:float=.19
    capture_lag:float=.070
    max_shift:float=.060
    bx_recenter:float=0.
    wg0:float=0.
    gz_shift:float=0.
    yawref:float=.12
    eweight:float=.015
    ratio:float=.22
    bias:float=0.
    steering:float=0.

def initial_plan():
    return Transition(cycles=33.,stop=45,duration=37.8,close=3.5,ang=.585,waist=.435,pz=.68,px=.291,
        hy=.205,hz=.667,gap=-.0003,gweight=4.,gwn=35.,share=.74,cguard=16.,
        speed=.155,chest_imp=.80,chest_max=.96,chest_depth=.0018,chest_friction_tau=.15,
        follow_pos=.85,aguard=24.,amargin=.02)

class Gate:
    """Wait for one-stride average load and supporting grade; lock to gait phase."""
    def __init__(self,r,rule):
        self.r=r;self.rule=rule
        self.count=0
        self.fired=False
        self.log={}
    def update(self,t,reading):
        c=self.rule
        if self.fired or c.disable:return False
        ok=reading[1]>=c.push and reading[3]>=c.slope
        self.count=self.count+1 if ok else 0
        if self.count*self.r.scene.dt<c.confirm:return False
        if c.terminal and self.r.ref.s<=self.r.surface.end+.075:return False
        period=2*self.r.ref.a.step_t
        shift=math.ceil((self.r.ref.travel(t)+c.lead)/period)
        self.log=dict(trigger_s=float(t),s=float(self.r.ref.s),load_N=float(reading[1]),
            grade_deg=float(reading[3]),cycle=int(shift))
        self.fired=True
        return True

class PacedApproach(Approach):
    """Feedback placement of swing feet using lateral capture-point error."""
    def attach(self,rule,d):
        self.rule=rule;self.obs=d;self.err=0.
        return self

    def shift_fraction(self,u):
        return blend((u-self.first)/(.75*self.duration))

    def at(self,t):
        vals=super().at(t)
        if self.rule.bx_recenter:
            h=self.shift_fraction(self.u(t))
            dx=-self.rule.bx_recenter*h
            vals[2][0]+=dx;vals[4][:,0]+=dx
        return vals

    def gap_sample(self,t):
        gap,vg,ag=super().gap_sample(t)
        if self.rule.wg0:
            h=self.phase(self.u(t))
            gap+=self.rule.wg0*(1.-h)
        return gap,vg,ag

    def sample(self,t):
        vals,v,a=super().sample(t)
        c=self.rule
        if c.capture:
            raw=self.obs.qpos[1]-vals[0][1]+c.capture_v*(self.obs.qvel[1]-v[0][1])
            self.err+=(raw-self.err)*min(1.,self.cfg.dt/max(1e-6,c.capture_lag))
            amp=blend((self.u(t)-self.first+.20)/.7)
            delta=np.clip(c.capture*self.err,-c.max_shift,c.max_shift)*amp
            vals[3][:,1]+=delta
        return vals,v,a

class Local:
    """Invert dynamics in an inertial frame on the final incline."""
    def __init__(self,r,opt,p,c):
        self.r=r
        sc=replace(r.scene,slope=r.grade.final_deg)
        g=replace(r.ref.b,stop_cycle=p.stop)
        k=replace(r.k1,ankle_guard=p.aguard,ankle_margin=p.amargin,hand_wn=p.hand_wn,
            wrist_wn=p.wrist_wn,follow_pos=p.follow_pos,ball_y_weight=p.lateral or r.k1.ball_y_weight,
            ball=p.ballw or r.k1.ball,base_xyz=p.bodyw or r.k1.base_xyz,base_r=p.bodyr or r.k1.base_r,
            torso=p.waistw or r.k1.torso,support_N=c.load_min,mu_diag=c.mu_diag,yaw_mix=c.yaw_mix,
            ball_wn=c.ball_wn,lateral_ball_wn=c.lateral_wn,knee_min=c.knee_min,
            lift_ratio=c.lift,f_lateral=c.lateral_cost,yawref=c.yawref,elbow_yaw=c.eweight,roll_ratio=c.ratio,
            bias_steer=c.bias,thrust_steer=c.steering)
        m=self.m=hybrid(sc,opt,p)
        self.d=mj.MjData(m)
        ref=PacedApproach(m,g,sc,opt,p).attach(c,self.d)
        self.ref=ref;self.ctl=BridgeController(m,sc,g,k,ref)
        self.ctl.qref=r.qref1.copy()
        # For the constant terminal speed s(u) = offset + v*u.
        end_u=r.ref.ugh+r.ref.transition_time
        self.offset=r.ref.station(end_u)-g.speed*end_u
        self.origin=r.surface.last+(self.offset-r.surface.end)*r.surface.last_R[:,0]
        self.B=r.surface.last_R
        self.rot=terrain.qy(r.surface.delta)

    def transform(self,d):
        e=self.d
        e.qpos[:]=d.qpos;e.qvel[:]=d.qvel
        for pos,vel in [(0,0),(36,35)]:
            e.qpos[pos:pos+3]=self.B.T@(d.qpos[pos:pos+3]-self.origin)
            mj.mju_mulQuat(e.qpos[pos+3:pos+7],self.rot,d.qpos[pos+3:pos+7])
            e.qvel[vel:vel+3]=self.B.T@d.qvel[vel:vel+3]
        mj.mj_fwdPosition(self.m,e)
        mj.mj_fwdVelocity(self.m,e)
    def action(self,d,t):
        self.transform(d)
        out=self.ctl.action(self.d,t)
        info=self.ctl.log
        for key in ('base','bref'):info[key]=self.origin+self.B@info[key]
        return out

def drive(name,p=None,c=None,short=True,save=False,log=0,plan=None,grade=None,config=None,prefix=None):
    p=p or initial_plan();c=c or Rule()
    plan=replace(plan or ramp_case()[0],cycles=p.stop)
    if prefix is not None and not short:raise ValueError('Only screening may use a prefix.')
    r,xml,o,_=prefix if prefix is not None else setup(plan,grade,p,config)
    m=r.m;d=r.d;dt=r.scene.dt
    start=0
    if short:
        cached=np.load(ROOT_OUT/'grade_seed_tmp.npz')
        i=np.argmin(abs(cached['times']-23.0))
        start=round(cached['times'][i]/dt)
        verify_state(m,d,cached['states'][i])
    flow=LoadEstimator(r);gate=Gate(r,c)
    local=None;bad=Counter()
    dim=dict(t=0,qpos=43,qvel=41,ctrl=29,tau=29,N=7,gap=0,gap_ref=0,alpha=0,
        chest_ref=0,qmargin=0,qp_viol=0,qp_eq=0,bref=3,base=3,w_hand=2,w_foot=2,sol=58,
        reading=6,s=0,active=0)
    size=round(p.duration/dt)-start
    arr={k:np.zeros((size,n) if n else size,dtype=float) for k,n in dim.items()}
    why='complete';j=0
    for j in range(size):
        t=(start+j)*dt
        mj.mj_forward(m,d)
        try:
            if local is None:
                d.ctrl[:]=r.action(t)
                info=dict(r.ctl.log)
                for key in ('base','bref'):info[key]=r.ref.world(info[key])
                arr['s'][j]=r.ref.s
            else:
                d.ctrl[:]=local.action(d,t)
                info=local.ctl.log
                arr['s'][j]=local.offset+local.ref.g.speed*local.ref.u(t)+local.ref.ds(local.ref.u(t))
        except (np.linalg.LinAlgError,RuntimeError,ValueError) as e:
            why='QP '+repr(e)
            j-=1;break
        arr['active'][j]=float(local is not None)
        arr['t'][j]=t;arr['qpos'][j]=d.qpos;arr['qvel'][j]=d.qvel;arr['ctrl'][j]=d.ctrl
        for key in ('gap','gap_ref','alpha','chest_ref','bref','base','w_hand','w_foot'):
            if key in info:arr[key][j]=info[key]
        if 'gap' not in info:arr['gap'][j]=capsule(m,d)[2]
        arr['qp_viol'][j]=info['viol'];arr['qp_eq'][j]=info['eq']
        arr['sol'][j,:len(info['sol'])]=info['sol']
        q=d.qpos[7:36]
        margin=np.minimum(q-m.jnt_range[1:30,0],m.jnt_range[1:30,1]-q)
        arr['qmargin'][j]=margin.min()
        mj.mj_step(m,d)
        arr['tau'][j]=d.actuator_force
        arr['N'][j]=forces(m,d,r.labels,bad)
        arr['reading'][j]=flow.measure(d,arr['qpos'][j,36:39])
        if gate.update(t+dt,flow.last):
            p=replace(p,cycles=float(gate.log['cycle']),switch=t+dt)
            local=Local(r,o,p,c)
            if log:print('TRIGGER',gate.log,flush=True)
        if log and j%log==0:
            q=arr['qpos'][j];n=arr['N'][j];reading=arr['reading'][j]
            print('%.3f s%.3f grade%.2f push%3.0f x%+.0f v%+.2f y%+.3f pitch%.2f+%.2f gap%+.2f N%3.0f,%3.0f+%3.0f/%3.0f bad%.0f j%d%+.3f'%(
                t,arr['s'][j],reading[3],reading[1],1000*(q[36]-arr['bref'][j,0]),d.qvel[35],q[37],
                2*math.atan2(q[5],q[3])+r.surface.delta,q[21],1000*arr['gap'][j],*n[:3],arr['chest_ref'][j],n[6],np.argmin(margin),margin.min()),flush=True)
        if d.qpos[2]<.53 or abs(d.qpos[37])>.20 or margin.min()<-.006 or abs(d.qvel).max()>35:
            why='unstable';break
        if np.any(d.qfrc_applied) or np.any(d.xfrc_applied):raise ArithmeticError('External assistance detected')
    if not np.array_equal(m.opt.gravity,r.world_gravity):raise ArithmeticError('Gravity has changed')
    A={k:x[:j+1] for k,x in arr.items()}
    out=summarize(name,A,bad,r.scene,r.ref.a,p,why)
    out['trigger']=gate.log
    out['pretravel']=float(out['pretravel']+r.ref.a.px+r.ref.a.bx-A['qpos'][0,36])
    out['travel']=float(out['travel']+r.ref.a.px+r.ref.a.bx-A['qpos'][0,36])
    if out['touch'] is not None:
        s=A['t']>out['touch']+.55
        s&=A['t']<r.ref.a.start+.5*r.ref.a.ramp+2*r.ref.a.step_t*p.stop-.25
        if s.any():
            n=A['N'][s,:3]
            out['chest_pct']=float(100*n[:,2].sum()/max(1e-9,n.sum()))
            out['idle_pct']=float(100*np.mean(n[:,2]<10.))
            out['chest_min']=float(n[:,2].min())
            out['chest_mean']=float(n[:,2].mean())
    print(compact(out),'chest',round(out.get('chest_pct',0.),2),'idle',round(out.get('idle_pct',0.),2),flush=True)
    if save:
        dest=ROOT_OUT/name
        np.savez_compressed(dest.with_suffix('.npz'),**A)
        rec=dict(scene=asdict(r.scene),pad=asdict(o),plan=asdict(plan),grade=asdict(r.grade),
            transition=asdict(p),rule=asdict(c),short=short,summary=out)
        dest.with_suffix('.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2),encoding='utf8')
        if not short:dest.with_suffix('.xml').write_text(xml,encoding='utf8')
    return A,out

def parse(args):
    p=initial_plan();c=Rule();pd={};cd={}
    for x in args:
        key,v=x.split('=',1)
        source=p if hasattr(p,key) else c
        val=getattr(source,key)
        (pd if source is p else cd)[key]=type(val)(v) if type(val)!=bool else v.lower() in ('1','yes','true')
    return replace(p,**pd),replace(c,**cd)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('parameters',nargs='*')
    ap.add_argument('--full',action='store_true')
    ap.add_argument('--report',type=int,default=120)
    ap.add_argument('--skip-save',action='store_true')
    args=ap.parse_args()
    _,out=drive(args.name,*parse(args.parameters),short=not args.full,save=not args.skip_save,log=args.report)
    print(out)
