"""Exchange real forces between the two palm groups and the chest pad.

The world is supplied by summit and the original 500 Hz hand gait controller
remains in use on the initial slope and at the crest. During the middle
portion we call hand_reach's 58-variable inverse dynamics controller and
supply its reference interface in crest's rotating tangent coordinates.
"""
from adaptive_stop import *
from run_stop import recipe
from walk import contact_metrics
from wbc import Reference
import sys
HAND_DIR=OUT.parent.parent.parent/'hand_reach'
sys.path.insert(0,str(HAND_DIR))
from hybrid_scene import Pad, IK, chest_D, capsule, CHEST_POS, CHEST_HALF, CHEST_R
from bridge_ref import blend, Transition
from bend_wbc import BendController

@dataclass(frozen=True)
class Relay:
    angle:float=17.
    first:float=20.
    close:float=4.
    back:float=33.
    retreat:float=4.5
    lead:float=.30
    unload:float=.53
    px:float=.316
    pz:float=.680
    pitch:float=.634
    waist:float=.459
    hy:float=.21
    hz:float=.685
    share:float=.68
    sway:float=-1.
    push_gap:float=-.0003
    gap_bias:float=-.064
    capture:float=1.5
    capture_v:float=.19
    capture_time:float=.070
    yaw_p:float=2.8
    yaw_d:float=.70
    lean_y:float=.7
    follow:float=.8
    steer:float=.19
    load_min:float=32.
    arm_ratio:float=.94
    wrist:float=65.
    gweight:float=4.
    cguard:float=17.
    jmargin:float=.10
    peak:float=7.65
    climb:float=1./6.
    speed:float=.265
    fore:float=0.
    trim:float=0.
    fore_v:float=.18
    fore_tau:float=.08
    fore_max:float=.048
    smooth_hand:bool=False
    supply:float=1.
    ankle_min:float=.05
    ankle_wn:float=31.
    spread:float=0.
    hand_phase:float=0.
    back_force:float=0.
    back_gain:float=1.
    back_gap:float=0.
    peak_force:float=0.
    after_fwd:float=0.
    ramp_fwd:float=0.
    pad_guard:bool=False
    preview:bool=True
    pad_depth:float=.000008
    gap_time:float=.006
    pad_effort:tuple=(8.,18.,34.,56.)
    overlap:float=0.
    headless:bool=True
    guarded:bool=True
    fixed:int=0
    detachment:int=1

def basis(cfg):
    data=json.loads((HAND_DIR/'recipes'/'early_deg16.json').read_text(encoding='utf8'))
    opt=replace(Pad(**data['pad']),arm_ratio=cfg.arm_ratio)
    script=replace(Transition(**data['transition']),ang=cfg.pitch,waist=cfg.waist,pz=cfg.pz,px=cfg.px,
        hy=cfg.hy,hz=cfg.hz,share=cfg.share,gweight=cfg.gweight,cguard=cfg.cguard,
        gap=cfg.push_gap,follow_pos=cfg.follow,jmargin=cfg.jmargin,wrist_wn=cfg.wrist)
    return opt,script

def assembly(surface,scene,p,headless=True):
    xml=xml_for(surface,scene)
    root=ET.fromstring(xml)
    torso=root.find(".//body[@name='torso_link']")
    con=root.find('contact')
    if headless:
        torso.remove(torso.find("./geom[@name='shell_head_link']"))
        for pair in list(con):
            if 'shell_head_link' in (pair.get('geom1'),pair.get('geom2')):con.remove(pair)
    ET.SubElement(torso,'geom',name='chest_pad',type='capsule',size='.043',
        fromto='.088 -.045 .248 .088 .045 .248',mass='0',rgba='.09 .38 .42 1',
        contype='8',conaffinity='3',condim='3',friction='.18 .005 .0001',
        solimp='.94 .99 .0007',solref='.018 1')
    bp=ET.SubElement(con,'pair',name='chest_ball',geom1='chest_pad',geom2='ball',
        condim='3',friction='.18 .18',solimp=f'{p.chest_imp} {p.chest_max} {p.chest_depth}',
        solref=f'{p.chest_tau} 1')
    if p.chest_friction_tau:bp.set('solreffriction',f'{p.chest_friction_tau} 1')
    for side in ('left','right'):
        names=['shell_'+side+'_'+link for link in ['elbow_link','wrist_roll_link','wrist_pitch_link','wrist_yaw_link']]
        names+=[side+'_bracket']+[side+f'_pad_{i}' for i in range(9)]
        for name in names:
            if root.find(".//geom[@name='"+name+"']") is not None:
                ET.SubElement(con,'pair',geom1='chest_pad',geom2=name,condim='3',friction='.18 .18')
    return ET.tostring(root,encoding='unicode')

def compare_body(old,m):
    for key in ['body_mass','body_inertia','jnt_range','jnt_actfrcrange','actuator_gainprm',
                'actuator_ctrlrange','dof_damping','dof_armature','dof_frictionloss']:
        if not np.array_equal(getattr(m,key),getattr(old,key)):raise ValueError('Unexpected changes in '+key)
    if (m.nu,m.nq,m.nv,m.neq)!=(29,43,41,0):raise ValueError('Must have G1 and a free stone.')
    for side in ('left','right'):
        g=m.geom(side+'_foot');b=old.geom(side+'_foot')
        if not all(np.array_equal(getattr(g,k),getattr(b,k)) for k in ['type','pos','quat','size']):
            raise ValueError('Foot geometry changed.')

class ExchangeReference:
    def __init__(self,sim,opt,p,cfg):
        self.r=sim
        self.ref=sim.ref
        self.g=sim.ref.a
        self.cfg=sim.nominal
        self.plan=p
        self.opt=opt
        self.c=cfg
        self.period=self.g.step_t*2
        self.t0=cfg.first*self.period
        self.t1=self.t0+cfg.close*self.period
        self.t2=cfg.back*self.period
        self.t3=self.t2+cfg.retreat*self.period
        self.chord=chest_D(IK(sim.replica),cfg.pitch,cfg.waist,cfg.pz)+cfg.push_gap
        self.delta=cfg.px+self.chord-self.ref.b.px-self.ref.b.bx
        self.neutral=chest_D(IK(sim.replica),self.ref.b.ang,self.ref.b.waist,self.ref.b.pz)
        self.gap0=.957*(self.ref.b.bx-self.neutral)
        self.err=0.
        self.fore_err=0.
        self.offset_y=0.
        self.rolling=lambda vel:sim.rolling_frame(sim.est.qpos[36:39],vel)
        if self.t1>=self.t2:raise ValueError('Exchange stages overlap.')
    @property
    def foot_R(self):return self.ref.foot_R
    def u(self,t):return self.ref.travel(t)
    def window(self,t):
        u=self.u(t)
        return self.t0-.50<=u<self.t3+.50
    def phase(self,u):
        return blend((u-self.t0)/(self.t1-self.t0))*blend((self.t3-u)/(self.t3-self.t2))
    def waist(self,t):
        return weighted(self.ref.g.waist,self.c.waist,self.phase(self.u(t)))
    def contact(self,t,touch):
        if touch is None:return 0.
        return self.plan.share*blend((t-touch)/self.plan.load_s)*blend((self.t2+self.c.unload-self.c.lead-self.u(t))/self.c.unload)
    def gain(self,t):
        u=self.u(t)
        back=weighted(1.,self.c.back_gain,blend((u-self.t2+.1)/.6))
        return back*blend((u-self.t0)/(.5*(self.t1-self.t0)))*blend((self.t3-u)/(.5*(self.t3-self.t2)))
    def gap_sample(self,t):
        h=.0005
        middle=self.phase(self.u(t));a=self.phase(self.u(t-h));b=self.phase(self.u(t+h))
        delta=self.plan.gap-self.gap0
        bias=self.c.gap_bias+self.c.back_gap*blend((self.u(t)-self.t2+.1)/.6)
        return self.gap0+delta*middle+bias*(1.-middle),delta*(b-a)/(2*h),delta*(a+b-2.*middle)/(h*h)
    def at(self,t):
        r=self.ref
        vals=r.at(t)
        u=self.u(t);h=self.phase(u);s=r.station(u)
        g=r.g if t==r.current_t else r.update(replace(r.a),s)
        surf=r.surface;c=self.c
        base,R,ball,feet,pads,rot,wf,wh=vals
        if h<=0.:return vals
        o,B=surf.frame(s)
        rebased=r.Q.T@B
        base+=rebased@np.array([h*(c.px-g.px),0.,h*(c.pz-g.pz)])
        base[1]+=self.offset_y
        feet[:,1]+=self.offset_y
        if c.sway>=0.:base[1]=weighted(base[1],c.sway*math.sin(math.pi/g.step_t*u)+self.offset_y,h)
        R=rebased@ry(weighted(g.ang,c.pitch,h))
        bx=weighted(g.bx,self.chord,h)
        px=weighted(g.px,c.px,h)
        sb=s+bx+px
        z=self.cfg.R-g.bpre
        sb+=z*math.sin(surf.angle(sb)-surf.angle(s))
        if c.smooth_hand and s>r.p.apex-1.90:
            stone,sb=r.center(s,replace(g,px=px,bx=bx),o,B)
        else:stone=surf.point(sb,z)
        stone[1]=ball[1]*(1.-h)
        ball=r.local(stone)
        if t==r.current_t:
            r.beta=surf.angle(sb);r.sb=sb
        hy=weighted(g.hy,c.hy,h)
        hz=weighted(g.hz,c.hz,h)
        theta=math.asin((hz-g.bpre-(stone-o)@B[:,2])/math.sqrt(self.cfg.R**2-hy*hy))
        xy=math.sqrt(1.-(hy/self.cfg.R)**2)
        for i in range(2):
            xh=u-g.phase_delay-c.hand_phase*h
            pc,hp,wh[i]=swing_path(xh,g.step_t,g.hand_ds+c.spread*h,i)
            travel=r.station(xh)-r.station(pc)+self.delta*(self.phase(xh)-self.phase(pc))*(blend(h/.18) if c.smooth_hand else 1.)
            phi=theta+g.recover*travel/self.cfg.R
            nx,ny,nz=xy*math.cos(phi),(2*i-1)*hy/self.cfg.R,-xy*math.sin(phi)
            n=np.array([nx,ny,nz]);ax=np.array([-ny,nx,0.])/math.hypot(nx,ny)
            rot[i]=rebased@np.column_stack([n,ax,np.cross(n,ax)])
            overlap=c.overlap*blend((u-self.t2+.55)/.55)*blend((self.t3-u)/1.15)
            wh[i]=weighted(wh[i],.50,overlap)
            pads[i]=ball-rot[i,:,0]*(self.cfg.R-g.xpre+hp*g.hand_clear*(1.-overlap))
        return base,R,ball,feet,pads,rot,wf,wh
    def sample(self,t):
        vals,v,a=Reference.sample(self,t)
        c=self.c;r=self.r
        raw=r.est.qpos[1]-vals[0][1]+c.capture_v*(r.est.qvel[1]-v[0][1])
        self.err+=(raw-self.err)*min(1.,self.cfg.dt/max(1.e-6,c.capture_time))
        amp=blend((self.u(t)-self.t0+.2)/.7)*blend((self.t3+.45-self.u(t))/.7)
        vals[3][:,1]+=np.clip(c.capture*self.err,-.06,.06)*amp
        if c.fore or c.trim:
            x=r.est.qpos[0]-vals[0][0]+c.fore_v*(r.est.qvel[0]-v[0][0])
            self.fore_err+=(x-self.fore_err)*min(1.,self.cfg.dt/max(.001,c.fore_tau))
            vals[3][:,0]+=np.clip(c.fore*self.fore_err-c.trim,-c.fore_max,c.fore_max)*self.phase(self.u(t))
        if c.ramp_fwd or c.after_fwd:
            u=self.u(t);forward=c.ramp_fwd*blend((u-self.t1+.35)/1.5)+c.after_fwd*blend((u-self.t2+.35)/1.)
            vals[3][:,0]-=forward*blend((self.t3-u)/1.5)
        return vals,v,a

class RelayControl:
    def __init__(self,sim,cfg,opt,p):
        self.sim=sim;self.cfg=cfg;self.original=sim.ctl.action
        self.ref=ExchangeReference(sim,opt,p,cfg)
        self.yerr=np.zeros(2)
        if cfg.pad_guard:
            from relay_pressure import PredictPad
            self.pad=PredictPad(sim,cfg)
        self.ctl=BendController(sim.replica,sim.nominal,sim.ref.a,replace(sim.k),self.ref)
        self.ctl.jc=np.empty((3,sim.replica.nv))
        self.ctl.tmin[:15]*=cfg.supply;self.ctl.tmax[:15]*=cfg.supply
        sim.ctl.action=self.run
    def run(self,d,t):
        r=self.sim;ref=self.ref
        if not ref.window(t):return self.original(d,t)
        c=self.cfg;cp=ref.plan;b=self.ctl
        b.qref=r.ctl.qref.copy();b.grav_bias=r.ctl.grav_bias
        b.k=replace(r.k,ankle_guard=c.ankle_wn,ankle_margin=c.ankle_min,hand_wn=cp.hand_wn,
            wrist_wn=cp.wrist_wn,follow_pos=cp.follow_pos,ball_y_weight=cp.lateral,
            support_N=c.load_min,mu_diag=.65,yaw_mix=8.,ball_wn=6.,lateral_ball_wn=5.,
            knee_min=.16,lift_ratio=0.,f_lateral=0.,yawref=.12,elbow_yaw=.015,roll_ratio=.22,
            bias_steer=0.,thrust_steer=0.,lateral_aim=0.)
        u=ref.u(t)
        if c.back_force:
            b.k.support_N+=c.back_force*blend((u-ref.t2+.55)/.55)*blend((ref.t3-u)/.65)
        if c.peak_force:
            b.k.support_N+=c.peak_force*blend((u-ref.t1+1.)/.55)*blend((ref.t1+.25-u)/.40)
        self.yerr+=(np.array([d.qpos[37],d.qvel[36]])-self.yerr)*min(1.,r.scene.dt/max(.001,c.steer))
        gain=blend((ref.phase(ref.u(t))-.5)*2)
        steer=-gain*(c.yaw_p*self.yerr[0]+c.yaw_d*self.yerr[1])
        b.qref[12]+=np.clip(steer,-.14,.14)
        ref.offset_y=np.clip(c.lean_y*gain*self.yerr[0],-.14,.14)
        u=b.action(d,t)
        r.ctl.log=b.log
        if c.pad_guard and ref.t2-.5<ref.u(t)<ref.t3+.2:
            commanded=self.pad.apply(d.qpos[7:36],t,u)
            r.ctl.log['pad_delta']=commanded-u
            u=commanded
        return u

def construct(cfg):
    p,f,r=preset('17b')
    p=replace(p,angle=cfg.angle,apex=cfg.peak,climb_speed=cfg.climb,low_speed=cfg.speed)
    opt,script=basis(cfg)
    if cfg.guarded:
        target,cap=recipe(cfg.fixed)
        target=replace(target,detach_mode=cfg.detachment)
        sim,initial,stop=new_controller(p,f,r,{},target,cap)
    else:
        sim,initial=reset_controller(p,f,r,{})
        stop=None
    xml=assembly(sim.surface,sim.scene,script,cfg.headless)
    m=mj.MjModel.from_xml_string(xml)
    compare_body(sim.m,m)
    d=mj.MjData(m)
    d.qpos[:]=sim.d.qpos;d.qvel[:]=sim.d.qvel;d.ctrl[:]=sim.d.ctrl
    sim.d=d;sim.m=m;mj.mj_forward(m,d)
    sim.labels=labels(m,sim.surface)
    sim.sites=[m.site(side+'_'+kind).id for kind in ('sole','palm') for side in ('left','right')]
    relay=RelayControl(sim,cfg,opt,script)
    return sim,p,f,r,relay,stop,xml
