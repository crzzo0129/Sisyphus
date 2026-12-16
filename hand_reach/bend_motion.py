"""Earlier load-triggered transfer while the feet still cross the bend.

This optional branch shares the same fixed physical terrain and unchanged
actuators. The controller computes a separate local tangent frame for the
feet and the sphere, including rolling acceleration normal to the surface.
"""
from grade_driver import *
from replay_grade import parameters
from bend_wbc import BendController
import hashlib

@dataclass(frozen=True)
class BendRule(Rule):
    slope:float=13.2
    push:float=80.
    terminal:bool=False
    min_ball:float=14.0
    z_adapt:float=1.
    bend_match:float=1.
    advance_feet:float=0.
    lateral_stop:float=0.
    tilt_tune:float=0.
    chest_force:float=0.
    slow_phase:float=0.
    only_hands:bool=False
    yaw_p:float=0.
    yaw_d:float=0.
    steer_lag:float=.19
    follow_y:float=0.
    turn_limit:float=.14
    angle_on:float=.5
    lean_roll:float=0.

class RollingGate(Gate):
    def update(self,t,reading):
        if reading[4]<self.rule.min_ball:
            self.count=0
            return False
        return super().update(t,reading)

class RollingReference(PacedApproach):
    def attach_curve(self,runner,offset,now):
        self.r=runner
        self.off=offset
        self.surface=runner.surface
        self.foot_R=np.zeros((2,3,3))
        self.slide_y=0.
        self.set_frame(now)
        return self
    def stage_s(self,u):
        return self.off+self.g.speed*u+self.ds(u)
    def set_frame(self,t):
        self.time=t
        self.s=self.stage_s(self.u(t))
        x,self.B=self.surface.frame(self.s)
        self.alpha=self.surface.angle(self.s)
        self.O=x-self.B[:,0]*(self.s-self.off)
        self.quat=terrain.qy(self.alpha)
    def local(self,x):
        return self.B.T@(x-self.O)
    def world(self,x):
        return self.O+self.B@x
    def rolling(self,bvel):
        Q=terrain.ry(-(self.beta-self.alpha))
        curvature=self.surface.curvature(self.sb)
        speed=Q[:,0]@bvel
        return Q[:,:2].T,Q[:,2],curvature*speed**2/(1.-self.cfg.R*curvature)

    def at(self,t):
        base,R,ball,feet,palms,rot,wf,wh=super().at(t)
        u=self.u(t);s=self.stage_s(u)
        surf=self.surface;cfg=self.cfg
        x,B=surf.frame(s)
        delta=self.B.T@B
        projected=self.local(x+B@(base-np.array([s-self.off,0,0])))
        sb=ball[0]+self.off
        sb+=ball[2]*math.sin(surf.angle(sb)-surf.angle(s))
        actual=surf.point(sb,ball[2])
        actual[1]=ball[1]
        zdelta=self.rule.z_adapt*((actual-x)@B[:,2]-ball[2])
        target=self.local(actual)
        if t==self.time:
            self.sb=sb;self.beta=surf.angle(sb)
        h=self.phase(u)
        for j in range(2):
            st=feet[j,0]+self.off
            a,T=surf.frame(st)
            foot_base=np.array([0.,feet[j,1],feet[j,2]])
            feet[j]=self.local(a+T@foot_base)
            if t==self.time:self.foot_R[j]=self.B.T@T
            n=rot[j,:,0]
            radius=np.linalg.norm(palms[j]-ball)
            if abs(zdelta)>1e-9:
                width=math.sqrt(max(1.e-8,1.-n[1]**2))
                refz=self.g.hz+(self.plan.hz-self.g.hz)*h-cfg.R
                angle=math.atan2(-n[2],n[0])+math.asin((refz-zdelta)/(cfg.R*width))-math.asin(refz/(cfg.R*width))
                nx,ny,nz=width*math.cos(angle),n[1],-width*math.sin(angle)
                n=np.array([nx,ny,nz])
                y=np.array([-ny,nx,0])/math.hypot(nx,ny)
                rot[j]=np.column_stack((n,y,np.cross(n,y)))
            rot[j]=delta@rot[j]
            palms[j]=target-rot[j,:,0]*radius
        projected[1]+=self.slide_y
        feet[:,1]+=self.slide_y
        return projected,delta@R,target,feet,palms,rot,wf,wh

class TangentController:
    def __init__(self,r,o,p,c):
        g=replace(r.ref.g)
        at=r.ref.travel(p.switch)
        speed=(r.ref.station(at+.001)-r.ref.station(at-.001))/.002
        offset=r.ref.station(at)-speed*at
        g=replace(g,speed=speed,stop_cycle=p.stop)
        self.time0=p.switch
        self.r=r;self.p=p;self.c=c
        sc=self.sc=replace(r.scene)
        m=self.m=hybrid(sc,o,p)
        self.d=mj.MjData(m)
        if c.only_hands:
            goal=r.ref.b
            nominal_D=chest_D(IK(m),goal.ang,goal.waist,goal.pz)
            p=replace(p,ang=goal.ang,waist=goal.waist,px=goal.px,pz=goal.pz,
                hy=goal.hy,hz=goal.hz,gap=goal.bx-nominal_D,gweight=0.,cguard=0.,
                lead=0.,bend=0.,drop=0.,lean=0.,sway=goal.sway,trigger=-.2,share=0.)
            c=replace(c,wg0=0.,bx_recenter=0.)
        k=replace(r.k,ankle_guard=p.aguard,ankle_margin=p.amargin,hand_wn=p.hand_wn,
            wrist_wn=p.wrist_wn,follow_pos=p.follow_pos,ball_y_weight=p.lateral or r.k.ball_y_weight,
            ball=p.ballw or r.k.ball,base_xyz=p.bodyw or r.k.base_xyz,base_r=p.bodyr or r.k.base_r,
            torso=p.waistw or r.k.torso,support_N=c.load_min,mu_diag=c.mu_diag,yaw_mix=c.yaw_mix,
            ball_wn=c.ball_wn,lateral_ball_wn=c.lateral_wn,knee_min=c.knee_min,
            lift_ratio=c.lift,f_lateral=c.lateral_cost,yawref=c.yawref,elbow_yaw=c.eweight,roll_ratio=c.ratio,
            bias_steer=c.bias,thrust_steer=c.steering)
        self.ref=RollingReference(m,g,sc,o,p).attach(c,self.d).attach_curve(r,offset,p.switch)
        self.ctl=BendController(m,sc,g,k,self.ref)
        self.ctl.jc=np.empty((3,m.nv))
        self.ctl.qref=r.ctl.qref.copy()
        self.off=offset
        self.yerr=np.zeros(2)
        self.y0=self.ctl.qref[12:14].copy()

    def action(self,d,t):
        ref=self.ref
        ref.set_frame(t)
        m,e=self.m,self.d
        e.qpos[:]=d.qpos;e.qvel[:]=d.qvel
        for pos,vel in [(0,0),(36,35)]:
            e.qpos[pos:pos+3]=ref.local(d.qpos[pos:pos+3])
            mj.mju_mulQuat(e.qpos[pos+3:pos+7],ref.quat,d.qpos[pos+3:pos+7])
            e.qvel[vel:vel+3]=ref.B.T@d.qvel[vel:vel+3]
        mj.mj_fwdPosition(m,e);mj.mj_fwdVelocity(m,e)
        self.ctl.grav_bias=self.ctl.mass*(m.opt.gravity-ref.B.T@self.r.world_gravity)
        self.sc.slope=self.r.grade.initial_deg+math.degrees(ref.alpha)
        c=self.c
        self.yerr+=(np.array([e.qpos[37],e.qvel[36]])-self.yerr)*min(1.,self.sc.dt/max(.001,c.steer_lag))
        gain=blend((ref.phase(ref.u(t))-c.angle_on)/max(.01,1.-c.angle_on))
        steer=-gain*(c.yaw_p*self.yerr[0]+c.yaw_d*self.yerr[1])
        steer=np.clip(steer,-c.turn_limit,c.turn_limit)
        self.ctl.qref[12:14]=self.y0+[steer,-c.lean_roll*steer]
        ref.slide_y=np.clip(c.follow_y*gain*self.yerr[0],-.14,.14)
        out=self.ctl.action(e,t)
        for key in ('base','bref'):self.ctl.log[key]=ref.world(self.ctl.log[key])
        return out

def trial_bend(name,p,c,source,short=True,save=False,log=0,seed_time=8.,recipe=None):
    if recipe is None:
        _,_,plan,grade,(sc,opt,_)=parameters(source)
        config=(sc,opt,p)
    else:plan,grade,config=recipe
    plan=replace(plan,cycles=p.stop)
    r,xml,o,_=setup(plan,grade,p,config)
    m=r.m;d=r.d;dt=r.scene.dt
    start=0
    if short:
        cached=np.load(ROOT_OUT/('bend_'+source+'_tmp.npz'))
        original=(ROOT_OUT/(source+'.xml')).read_bytes()
        assert cached['xml_hash'].item()==hashlib.sha256(original).hexdigest()
        assert original.decode('utf8').replace('\r\n','\n')==xml
        i=np.argmin(abs(cached['times']-seed_time))
        start=round(cached['times'][i]/dt)
        verify_state(m,d,cached['states'][i])
    flow=LoadEstimator(r);gate=RollingGate(r,c)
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
                arr['s'][j]=local.ref.s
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
            local=TangentController(r,o,p,c)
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
            transition=asdict(p),rule=asdict(c),short=short,summary=out,switch_source=source)
        dest.with_suffix('.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2),encoding='utf8')
        if not short:dest.with_suffix('.xml').write_text(xml,encoding='utf8')
    return A,out


def options(extra):
    p,c,_,_,_=parameters('ramp_chest_15b')
    p=replace(p,stop=44,duration=36.5)
    c=BendRule(**{k:v for k,v in vars(c).items() if k not in ('push','slope','terminal')})
    pd={};cd={}
    for x in extra:
        key,v=x.split('=',1)
        if key=='gate_lead':key='lead';obj=c
        else:obj=p if hasattr(p,key) else c
        val=getattr(obj,key)
        (pd if obj is p else cd)[key]=type(val)(v) if type(val)!=bool else v.lower() in ('1','yes','true')
    return replace(p,**pd),replace(c,**cd)

def repeat(tag,name):
    base=json.loads((ROOT_OUT/(tag+'.json')).read_text(encoding='utf8'))
    p=Transition(**base['transition']);c=BendRule(**base['rule'])
    plan=ramp.RampPlan(**base['plan']);grade=terrain.Grade(**base['grade'])
    cfg=(Scene(**base['scene']),Pad(**base['pad']),p)
    return trial_bend(name,p,c,base['switch_source'],short=False,save=True,recipe=(plan,grade,cfg))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('parameters',nargs='*')
    ap.add_argument('--source',default='grade_end16')
    ap.add_argument('--start',type=float,default=8.)
    ap.add_argument('--full',action='store_true')
    ap.add_argument('--report',type=int,default=200)
    ap.add_argument('--skip-save',action='store_true')
    ap.add_argument('--repeat')
    args=ap.parse_args()
    if args.repeat:_,out=repeat(args.repeat,args.name)
    else:_,out=trial_bend(args.name,*options(args.parameters),args.source,short=not args.full,
        save=not args.skip_save,log=args.report,seed_time=args.start)
    print(out)
