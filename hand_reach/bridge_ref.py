"""Lead the feet ahead of the rolling stone to approach the chest."""
from hybrid_scene import *
from walk import swing_path,phase_blend
from dataclasses import dataclass,replace

@dataclass(frozen=True)
class Transition:
    # Begin after six complete cycles. One cycle covers both legs.
    cycles:float=6.
    close:float=3.
    stop:int=9
    switch:float=4.8
    ang:float=.52
    waist:float=.39
    pz:float=.681
    px:float=.24
    hy:float=.21
    hz:float=.675
    gap:float=-.0015
    trigger:float=.00005
    gwn:float=27.
    gweight:float=2.5
    load_s:float=.42
    share:float=.94
    drag:float=.18
    vsoft:float=.03
    fweight:float=.035
    tweight:float=.15
    lower:float=.40
    upper:float=135.
    jguard:float=20.
    jmargin:float=.036
    aguard:float=18.
    amargin:float=.022
    wrist_wn:float=65.
    hand_wn:float=24.
    follow_pos:float=1.18
    pex:float=.0
    duration:float=11.
    cguard:float=0.
    cpre:float=.00065
    speed:float=0.
    slow:float=.7
    smooth:float=1.6
    adjust:float=0.
    zamp:float=0.
    sway:float=0.
    lateral:float=0.
    ballw:float=0.
    bodyw:float=0.
    bodyr:float=0.
    waistw:float=0.
    chest_tau:float=.018
    chest_imp:float=.94
    chest_max:float=.99
    chest_depth:float=.0007
    chest_friction_tau:float=0.
    withdraw:float=0.
    open_time:float=.62
    free_y:float=.24
    free_z:float=.625
    free_gap:float=.052
    goalshare:float=1.
    stage:float=7.72
    ramp2:float=1.20
    lead:float=0.
    lean:float=0.
    bend:float=0.
    drop:float=0.
    reach:float=0.
    anchor:float=0.
    guard_roll:float=0.
    guard_rm:float=.025

def blend(u):
    return smooth(min(1.,max(0.,u)))

class Approach(Hands):
    def __init__(self,m,g,sc,o,plan):
        super().__init__(g,sc,o)
        self.plan=plan
        ik=IK(m)
        self.D=chest_D(ik,plan.ang,plan.waist,plan.pz)
        self.D2=chest_D(ik,plan.ang+plan.lean,plan.waist+plan.bend,plan.pz-plan.drop)
        self.D0=chest_D(ik,g.ang,g.waist,g.pz)
        self.delta=plan.px-g.px+self.D-g.bx+plan.gap
        self.first=2*g.step_t*plan.cycles
        self.duration=2*g.step_t*plan.close
        self.end=2*g.step_t*g.stop_cycle

    def u(self,t):
        g=self.g
        return clock(t-g.start,g.ramp)-(clock(t-g.start-self.end,g.ramp) if g.stop_cycle else 0.)

    def ds(self,u):
        p=self.plan
        return (p.speed-self.g.speed)*clock(u-self.first-p.slow,p.smooth) if p.speed else 0.

    def phase(self,u):
        return blend((u-self.first)/self.duration)

    def gain(self,t):
        return blend((self.u(t)-self.first)/(.5*self.duration))

    def shift(self,u):
        return blend((u-self.u(self.plan.stage))/self.plan.ramp2)

    def waist(self,t):
        return self.g.waist+(self.plan.waist-self.g.waist)*self.phase(self.u(t))+self.plan.bend*self.shift(self.u(t))

    def gap_sample(self,t):
        h=.0005
        u=self.u(t)
        y=self.phase(u)
        ym=self.phase(self.u(t-h));yp=self.phase(self.u(t+h))
        base=.957*(self.g.bx-self.D0)
        delta=self.plan.gap-base
        return base+delta*y,delta*(yp-ym)/(.001),delta*(ym+yp-2*y)/(h*h)

    def contact(self,t,touch):
        if touch is None:return 0.
        base=self.plan.share*blend((t-touch)/self.plan.load_s)
        return base+(self.plan.goalshare-base)*self.release(t)

    def release(self,t):
        return blend((t-self.plan.withdraw)/self.plan.open_time) if self.plan.withdraw else 0.

    def at(self,t):
        g,p,cfg=self.g,self.plan,self.cfg
        data=super().at(t)
        u=self.u(t)
        h=self.phase(u)
        if u<self.first-.5:return data
        center,R,ball,feet,palms,rot,Wf,Wh=data
        shift=self.ds(u)
        b=self.shift(u)
        center[0]+=h*(p.px-g.px)+shift+b*p.lead*(1.-p.anchor)
        center[2]-=b*p.drop
        center[2]+=h*p.zamp*math.cos(2*math.pi*u/g.step_t)
        if p.sway:center[1]*=1.+h*(p.sway/g.sway-1.)
        center[2]+=h*(p.pz-g.pz)
        R[:]=rotation_from_y(g.ang+(p.ang-g.ang)*h+p.lean*b)
        ball[0]+=self.delta*h+shift+b*(p.lead*(1.-p.anchor)+self.D2-self.D+p.reach)
        hy=g.hy+(p.hy-g.hy)*h
        hz=g.hz+(p.hz-g.hz)*h
        released=self.release(t)
        hy+=released*(p.free_y-hy)
        hz+=released*(p.free_z-hz)
        theta=math.asin((hz-cfg.R)/math.sqrt(cfg.R**2-hy**2))
        xy=math.sqrt(1-(hy/cfg.R)**2)
        for i in range(2):
            if p.speed:
                tc,_,_=swing_path(u,g.step_t,g.double,i)
                feet[i,0]+=self.ds(tc)-self.shift(tc)*p.lead*p.anchor
            pc,hp,Wh[i]=swing_path(u-g.phase_delay,g.step_t,g.hand_ds,i)
            travel=g.speed*(u-g.phase_delay-pc)+self.delta*(self.phase(u-g.phase_delay)-self.phase(pc))
            travel+=self.ds(u-g.phase_delay)-self.ds(pc)
            phi=theta+g.recover*travel*(1.-released)/cfg.R
            nx,ny,nz=xy*math.cos(phi),(2*i-1)*hy/cfg.R,-xy*math.sin(phi)
            normal=np.array([nx,ny,nz])
            clearance=(hp*g.hand_clear+p.pex*h)*(1.-released)+p.free_gap*released
            palms[i]=ball-normal*(cfg.R-g.xpre+clearance)
            tangent=np.array([-ny,nx,0])/math.sqrt(nx*nx+ny*ny)
            rot[i,:,0]=normal
            rot[i,:,1]=tangent
            rot[i,:,2]=np.array([-nz*tangent[1],nz*tangent[0],nx*tangent[1]-ny*tangent[0]])
        return data
