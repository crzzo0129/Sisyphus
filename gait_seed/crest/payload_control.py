"""Known-mass reference design for the steep, free-root relay.

Load adjusts hand and posture targets for expected gravity. Approach
applies a filtered lateral landing correction before the chest transfer.
LeanIn runs the one-step arm guard through docking. Home manages ankle
pitch and the lateral landing reference when handing back to the palms.
No simulated contacts or accelerations are prescribed.
"""
from foot_support import *
from relay_pressure import PredictPad

@dataclass(frozen=True)
class Load:
    lower:float=.70
    high:float=.64
    shorten:float=1.
    bend:float=0.
    narrower:float=0.
    pad_drop:float=.5
    support:float=36.
    lift:float=-1.
    arm:float=.98
    shoulder:float=0.
    yaw:float=-1.
    lead:float=.55
    derivative:float=0.
    base18:float=0.
    adv:float=.010
    lean:float=.021
    low_support:float=0.
    altitude:float=-.006
    arm_space:float=.003

def adjust_design(L):
    def apply(sim,p,g0,g1,k0,k1):
        M=sim.m.body_subtreemass[sim.m.body('pelvis').id]
        def ref(g,angle,a):
            u=math.radians(angle)
            load=((p.mass-30.)/M)*(math.sin(u)+sim.scene.rolling/sim.scene.R*math.cos(u))
            shift=a*load
            shape=math.sqrt(g.pz**2+g.px**2-(g.px+shift)**2)-g.pz
            return replace(g,px=g.px+shift,pz=g.pz+L.shorten*shape,ang=g.ang+L.bend*load,
                           hz=g.hz+L.pad_drop*shape,hy=g.hy-L.narrower,bx=g.bx+L.shoulder)
        if L.base18:
            # Tangent-frame 18-degree upper-body design, continued to
            # steeper grades with a first-order adjustment to posture.
            from steep import designs
            spec=designs('aim18')[1]
            u=p.angle-18.
            g1=replace(g1,px=spec.px+u*L.adv,pz=spec.pz-u*L.adv*.42,
                ang=spec.pitch+u*L.lean,bx=spec.bx+u*L.arm_space,hz=spec.hand_z+u*L.altitude,
                fy=spec.fy,sway=g1.sway*spec.fy/g1.fy,hand_ds=spec.hand_ds,sphere_sway=spec.sphere_sway,
                foot_clear=spec.foot_height)
            k1=replace(k1,ball=spec.x_weight,ball_wn=spec.x_wn,lateral_ball_wn=spec.y_wn,
                ball_y_weight=spec.y_weight,mu_foot=spec.traction,mu_diag=spec.diagonal,
                follow_pos=spec.finger_follow,lift_ratio=spec.lift,ankle_margin=spec.ankle_margin,
                yaw_mix=spec.yaw_mix,bias_steer=spec.bias_steer)
            sim.ctl.tmin[12:15]=spec.waist_ratio*sim.m.jnt_actfrcrange[13:16,0]
            sim.ctl.tmax[12:15]=spec.waist_ratio*sim.m.jnt_actfrcrange[13:16,1]
        g0=ref(g0,p.initial,L.lower);g1=ref(g1,p.angle,L.high)
        k0=replace(k0,support_N=L.low_support or L.support)
        k1=replace(k1,support_N=L.support,lateral_aim=L.lead,lateral_aim_d=L.derivative,
                   lift_ratio=L.lift if L.lift>=0. else k1.lift_ratio,
                   yaw_mix=L.yaw if L.yaw>=0. else k1.yaw_mix)
        if not 0.<L.arm<=1.:raise ValueError('Must stay within physical torque limits.')
        sim.ctl.tmin[15:]=sim.m.jnt_actfrcrange[16:30,0]*L.arm
        sim.ctl.tmax[15:]=sim.m.jnt_actfrcrange[16:30,1]*L.arm
        return g0,g1,k0,k1
    return apply

@dataclass(frozen=True)
class Lead:
    boost:float=0.
    aim:float=0.
    force:float=0.
    lateral:float=0.
    bx:float=0.
    px:float=0.
    tilt:float=0.
    rate:float=.16
    kp:float=0.
    kd:float=.18
    deadband:float=.012
    fade:float=1.4
    begin:float=0.
    align:float=0.
    elbow:float=0.
    elbow_margin:float=.055

class Approach:
    def __init__(self,sim,relay,settings):
        self.sim=sim;self.relay=relay;self.settings=settings
        self.original=sim.ctl.action
        self.sample=sim.ctl.ref.sample
        self.err=0.;self.w=0.
        sim.ctl.action=self.action
        sim.ctl.ref.sample=self.at
        if settings.elbow>0.:
            old_eq=sim.ctl.eq
            idx=np.array([18,25])
            lower=sim.m.jnt_range[1+idx,0]+settings.elbow_margin
            w=settings.elbow
            def safe_eq(A,b):
                if self.w and len(A)==6 and np.any(A[:,:6]):
                    J=np.zeros((2,A.shape[1]))
                    J[[0,1],idx+6]=-1.
                    sim.ctl.le(J,2.*w*sim.est.qvel[6+idx]+w*w*(sim.est.qpos[7+idx]-lower))
                return old_eq(A,b)
            sim.ctl.eq=safe_eq

    def at(self,t):
        vals,v,a=self.sample(t);c=self.settings
        if self.w:
            raw=self.sim.est.qpos[1]-vals[0][1]+c.kd*(self.sim.est.qvel[1]-v[0][1])
            self.err+=(raw-self.err)*min(1.,.002/max(c.rate,.001))
            corr=np.sign(self.err)*max(0.,abs(self.err)-c.deadband)
            vals[3][:,1]+=self.w*np.clip(c.kp*corr,-.065,.065)
            vals[0][0]+=self.w*c.px
            vals[2][0]+=self.w*c.bx
            vals[4][:,0]+=self.w*c.bx
            vals[1][:]=vals[1]@ry(self.w*c.tilt)
        return vals,v,a

    def action(self,d,t):
        c=self.settings;r=self.relay.ref;k=self.sim.k
        self.w=blend((r.t0-.5-r.u(t))/c.fade)*blend((t-c.begin)/.8)
        if not self.w:return self.original(d,t)
        old=vars(k).copy()
        for key,inc in [('ball_wn',c.boost),('ball',c.aim),('support_N',c.force),
                        ('lateral_aim',c.lateral),('follow_pos',c.align)]:
            setattr(k,key,getattr(k,key)+inc*self.w)
        try:return self.original(d,t)
        finally:vars(k).update(old)

class LeanIn:
    def __init__(self,sim,relay,depth):
        if not 0.<depth<=.0003:raise ValueError('Expected metres')
        old=sim.action;r=relay.ref
        self.predict=PredictPad(sim,replace(relay.cfg,pad_depth=depth))
        def action(t):
            target=old(t)
            if r.t0-.15<=r.u(t)<min(r.t1+.65,r.t2-.60):
                update=self.predict.apply(sim.d.qpos[7:36],t,target)
                sim.ctl.log['pad_delta']=update-target
                target=update
            return target
        sim.action=action

@dataclass(frozen=True)
class Return:
    reserve:float=.080
    knee:float=0.
    minimum_depth:float=0.
    wn:float=40.
    engage:float=-.40
    full:float=.35
    fade:float=1.
    hold:float=.4
    steer_y:float=0.
    steer_rate:float=.08
    steer_look:float=.20
    zone:float=.004
    center_x:float=0.
    center_z:float=0.
    up:float=0.
    trim_y:float=0.
    drop:float=0.
    boost:float=0.
    lift:float=0.
    follow:float=0.
    shift:float=0.
    end_s:float=0.
    post_y:float=0.
    post_start:float=-1.25
    post_up:float=0.
    post_gain:float=0.
    post_aim:float=0.
    post_lift:float=0.
    post_force:float=0.

class DepthGuard(PredictPad):
    """Prefer the smallest correction that reaches a requested indentation."""
    def __init__(self,sim,cfg,depth):
        super().__init__(sim,cfg)
        if not 0.<depth<=.0002:raise ValueError('Depth is expressed in metres.')
        self.depth=depth

    def apply(self,q,t,u):
        x=self.r.d;m=self.r.m
        wt=self.r.ctl.log['w_hand'];hand=int(np.argmax(wt))
        if wt[hand]<.55:return u
        site=self.site[hand]
        n=x.qpos[36:39]-x.site_xpos[site]
        length=np.linalg.norm(n)
        if abs(length-.72)>.007:return u
        value=self.predict(u)
        if value<=-self.depth:return u
        best=u
        arm=slice(15+7*hand,22+7*hand)
        mj.mj_jacSite(m,x,self.jac,None,site)
        mech=self.jac[:,6:35][:,arm].T@(n/length)
        for load in self.c.pad_effort:
            z=u.copy();tau=self.kp[arm]*(z[arm]-q[arm])+mech*load
            tau=np.clip(tau,self.limits[arm,0],self.limits[arm,1])
            z[arm]=np.clip(q[arm]+tau/self.kp[arm],self.range[arm,0],self.range[arm,1])
            new=self.predict(z)
            if new<value:best=z;value=new
            if new<=-self.depth:break
        return best

class Home:
    def __init__(self,sim,relay,settings):
        self.sim=sim;self.relay=relay;self.opt=settings
        self.err=0.;self.amp=0.;self.gap=0.;self.post=0.
        if settings.minimum_depth:
            relay.pad=DepthGuard(sim,relay.cfg,settings.minimum_depth)
        self.install(relay.ctl)
        self.install(sim.ctl)

    def install(self,control):
        act=control.action;at=control.ref.sample
        c=self.opt;r=self.relay.ref;sim=self.sim

        def targets(t):
            vals,v,a=at(t)
            if self.amp<=0. and self.post<=0.:return vals,v,a
            vals[0][0]+=self.amp*c.center_x
            vals[0][2]+=self.amp*c.center_z
            vals[3][:,0]+=self.amp*c.up+self.post*c.post_up
            vals[4][:,2]-=self.amp*c.drop
            raw=sim.est.qpos[1]-vals[0][1]+c.steer_look*(sim.est.qvel[1]-v[0][1])
            self.err+=(raw-self.err)*min(1.,.002/max(c.steer_rate,.001))
            corr=np.sign(self.err)*max(0.,abs(self.err)-c.zone)
            vals[3][:,1]+=np.clip((self.amp*c.steer_y+self.post*c.post_y)*corr,-.052,.052)
            return vals,v,a

        def run(d,t):
            u=r.u(t)
            end=(c.end_s if c.end_s else r.t3)+c.hold
            self.amp=blend((u-r.t2-c.engage)/(c.full-c.engage))*blend((end+c.fade-u)/c.fade)
            post=any([c.post_y,c.post_gain,c.post_aim,c.post_up,c.post_lift,c.post_force])
            self.post=(blend((u-r.t3-c.post_start)/1.4)*blend((.6-sim.ref.flat)/.5)) if post else 0.
            if self.amp<=0. and self.post<=0.:return act(d,t)
            k=control.k;old=vars(k).copy();w=self.amp
            k.ankle_margin=weighted(k.ankle_margin,c.reserve,w)
            k.ankle_guard=weighted(k.ankle_guard,c.wn,w)
            if c.knee:k.knee_min=weighted(k.knee_min,c.knee,w)
            for key,inc in [('lateral_aim',c.trim_y),('ball_wn',c.boost),('lift_ratio',c.lift),
                            ('follow_pos',c.follow),('support_N',c.shift)]:
                setattr(k,key,getattr(k,key)+inc*w)
            for key,inc in [('lateral_aim',c.post_aim),('ball_wn',c.post_gain),('lift_ratio',c.post_lift),
                            ('support_N',c.post_force)]:
                setattr(k,key,getattr(k,key)+inc*self.post)
            try:return act(d,t)
            finally:vars(k).update(old)
        control.action=run
        control.ref.sample=targets
