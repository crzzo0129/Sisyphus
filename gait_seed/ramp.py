"""Physical simulation on a genuine lower plane, ramp transition and upper plane.

The controller re-expresses its instantaneous inertial state and its targets
in the local tangent basis. Its kinematic replica is never integrated. Only
the 29 position commands are passed to the full static-geometry simulation.
"""
from dataclasses import dataclass,asdict,replace
import argparse,math,json,time,hashlib
import numpy as np
import mujoco as mj
from scene import Scene,make,OUT
from terrain import Grade,Surface,ry,qy,make_ramp,contact_labels,ramp_xml
from walk import Walk,Gains,Walker,Controller,Reference,clock,swing_path,phase_blend,contact_metrics
from baseline import config

@dataclass(frozen=True)
class RampPlan:
    low:str='balanced12'
    high:str='steep15'
    cycles:int=42
    hold_s:float=2.75
    speed_low:float=.265
    speed_high:float=.19
    ball_weight:float=.56
    # Fraction of the angular difference between sphere and stance in the
    # rolling model; zero keeps the flat-terrain local tangent approximation.
    model_ball_weight:float=1.
    speed_begin:float=.8
    speed_end:float=5.35
    palm_height_adapt:float=1.
    lateral_weight:float=0.
    footprint_shift:float=0.
    support_N:float=-1.
    follow_pos:float=-1.
    guard_knee:float=-1.
    guard_ankle:float=-1.
    constant_y_gain:bool=True
    align_feet:bool=True
    final_lateral_weight:float=0.
    final_follow:float=-1.
    final_support:float=-1.
    final_floor_pitch:float=-1.
    final_wrist_wn:float=-1.
    final_hz:float=-1.
    final_sway_ratio:float=1.
    final_fb_y:float=0.
    final_fy:float=-1.
    final_sphere_sway:float=-1.
    final_px:float=-1.
    final_pz:float=-1.
    final_bx:float=-1.
    final_sphere_aim:float=-1.
    tile9:bool=False
    arm_ratio:float=1.
    final_ball_wn:float=-1.
    final_ball_weight:float=-1.
    mu_diag:float=0.
    yaw_mix:float=0.
    final_yaw_mix:float=-1.
    sole_position:float=.05
    foot_r:float=.65
    foot_force_weight:float=.004

def interp_fields(a,b):
    return [(key,v,getattr(b,key)-v) for key,v in vars(a).items() if getattr(b,key)!=v]

def mix_fields(obj,changes,h):
    for key,a,delta in changes:setattr(obj,key,a+delta*h)

def weighted(a,b,u):return a+(b-a)*u

class RampReference(Reference):
    def __init__(self,plan,surface,cfg,g0,g1):
        self.plan=plan
        self.surface=surface
        self.cfg=cfg
        self.a=g0;self.b=g1
        self.g=replace(g0)
        self.changes=interp_fields(g0,g1)
        self.duration=2*g0.step_t*plan.cycles
        self.end=self.duration+g0.start+g0.ramp+plan.hold_s
        self.ugh=plan.speed_begin/plan.speed_low
        self.transition_time=2*(plan.speed_end-plan.speed_begin)/(plan.speed_low+plan.speed_high)
        self.set_origin(0.)

    def station(self,u):
        p=self.plan
        x=(u-self.ugh)/self.transition_time
        i=0. if x<=0. else x-.5 if x>=1. else x**3*(1.-.5*x)
        return u*p.speed_low+(p.speed_high-p.speed_low)*self.transition_time*i

    def travel(self,t):
        g=self.a
        return clock(t-g.start,g.ramp)-clock(t-g.start-self.duration,g.ramp)

    def progress(self,s):
        surface=self.surface;f=self.plan.ball_weight
        if abs(surface.delta)<1.e-10:return 0.
        return ((1-f)*surface.angle(s)+f*surface.angle(s+1.4))/surface.delta

    def set_origin(self,t):
        s=self.station(self.travel(t))
        self.current_t=t
        self.s=s
        self.h=self.progress(s)
        self.o,self.Q=self.surface.frame(s)
        self.base0=np.array([s,0.,0.])
        self.alpha=self.surface.angle(s)
        self.foot_R=np.zeros((2,3,3))
        mix_fields(self.g,self.changes,self.h)

    def local(self,p):return (p-self.o)@self.Q+self.base0
    def world(self,p):return (p-self.base0)@self.Q.T+self.o

    def at(self,t):
        surface,plan,cfg=self.surface,self.plan,self.cfg
        u=self.travel(t)
        s=self.station(u)
        h=self.progress(s)
        g=self.g if t==self.current_t else replace(self.a)
        if g is not self.g:mix_fields(g,self.changes,h)
        ground,B=surface.frame(s)
        T=g.step_t
        lateral_t=t-g.start-.5*g.ramp+g.sway_phase
        wave=(math.sin(math.pi/T*lateral_t)*phase_blend(lateral_t+.37,.48)*
              phase_blend(self.duration-lateral_t+.37,.48))
        pelvis=ground+B@np.array([g.px,g.sway*wave,g.pz])
        root_R=B@ry(g.ang)
        sb=s+g.px+g.bx
        db=surface.angle(sb)-surface.angle(s)
        sb+=(cfg.R-g.bpre)*math.sin(db)
        ball=surface.point(sb,cfg.R-g.bpre)
        ball[1]=g.sphere_sway*wave
        zball=B[:,2]@(ball-ground)
        offset=(cfg.R-g.bpre)+plan.palm_height_adapt*(zball-cfg.R+g.bpre)
        angle0=math.asin((g.hz-g.bpre-offset)/math.sqrt(cfg.R**2-g.hy**2))
        xy=math.sqrt(1.-(g.hy/cfg.R)**2)
        feet=np.zeros((2,3));palms=feet.copy();rot=np.zeros((2,3,3))
        Wf=np.zeros(2);Wh=np.zeros(2)
        if t==self.current_t:
            self.sb=sb
            self.beta=surface.angle(sb)
        for i in range(2):
            tc,z,Wf[i]=swing_path(u,T,g.double,i)
            sf=self.station(tc)
            ft,F=surface.frame(sf)
            width=weighted(self.a.fy,self.b.fy,self.progress(sf))
            feet[i]=ft+F@np.array([0.,(1-2*i)*width,-g.zpre+g.foot_clear*z])
            if t==self.current_t:self.foot_R[i]=self.Q.T@F
            pc,hp,Wh[i]=swing_path(u-g.phase_delay,T,g.hand_ds,i)
            phi=angle0+g.recover*(self.station(u-g.phase_delay)-self.station(pc))/cfg.R
            nx,ny,nz=xy*math.cos(phi),(2*i-1)*g.hy/cfg.R,-xy*math.sin(phi)
            n=np.array([nx,ny,nz])
            tan=np.array([-ny,nx,0.])/math.hypot(nx,ny)
            R=np.empty((3,3))
            R[:,0]=n;R[:,1]=tan
            R[:,2]=[-nz*tan[1],nz*tan[0],nx*tan[1]-ny*tan[0]]
            rot[i]=self.Q.T@B@R
            palms[i]=ball-(B@n)*(cfg.R-g.xpre+hp*g.hand_clear)
        return (self.local(pelvis),self.Q.T@root_R,self.local(ball),
                self.local(feet),self.local(palms),rot,Wf,Wh)

class Runner:
    def __init__(self,plan=RampPlan(),grade=Grade(),scene=None,physics=None):
        self.plan=plan
        self.grade=grade
        self.surface=Surface(grade)
        sc,g0,k0=config(plan.low)
        _,g1,k1=config(plan.high)
        if plan.tile9:
            # Endpoint templates from independent hand_reach pressure tests
            # tile9_matched and s15_d1220w60f85, here with one fixed world.
            from tiled_palm import CALIBRATED_TAU
            sc=replace(sc,pad_tau=CALIBRATED_TAU)
            g0=replace(g0,px=.222,pz=.691,bx=1.18,hz=.775,phase_delay=.032,hand_ds=.144)
            k0=replace(k0,wrist_wn=65.,sphere_aim=1.,follow_pos=1.18,knee_guard=18.,knee_min=.16,
                       support_N=32.,ball_y_weight=2.)
            g1=replace(g1,px=.263,bx=1.22,hz=.735,hand_ds=.144)
            k1=replace(k1,wrist_wn=65.,sphere_aim=1.,follow_pos=.85,knee_guard=18.,knee_min=.16,
                       support_N=32.,ball_wn=6.,ball_y_weight=3.3)
        if (g0.step_t,g0.ramp,g0.start)!=(g1.step_t,g1.ramp,g1.start):
            raise ValueError("Both gait templates must use the same clock.")
        self.scene=scene or replace(sc,slope=grade.initial_deg)
        g0=replace(g0,speed=plan.speed_low,stop_cycle=plan.cycles,px=g0.px+plan.footprint_shift)
        g1=replace(g1,speed=plan.speed_high,stop_cycle=plan.cycles,px=g1.px+plan.footprint_shift)
        for k in (k0,k1):
            if plan.constant_y_gain and k.lateral_ball_wn<=0.:k.lateral_ball_wn=k.ball_wn
            if plan.guard_knee>=0.:k.knee_guard=plan.guard_knee
            if plan.guard_ankle>=0.:k.ankle_guard=plan.guard_ankle
            if plan.lateral_weight>0.:k.ball_y_weight=plan.lateral_weight
            if plan.support_N>=0.:k.support_N=plan.support_N
            if plan.follow_pos>=0.:k.follow_pos=plan.follow_pos
        for k in (k0,k1):
            k.mu_diag=plan.mu_diag
            k.yaw_mix=plan.yaw_mix
            k.sole_position=plan.sole_position
            k.foot_r=plan.foot_r
            k.f_foot=plan.foot_force_weight
        if plan.final_yaw_mix>=0.:k1.yaw_mix=plan.final_yaw_mix
        if plan.final_lateral_weight>0.:
            if k0.ball_y_weight<=0.:k0.ball_y_weight=k0.ball
            k1.ball_y_weight=plan.final_lateral_weight
        if plan.final_follow>=0.:k1.follow_pos=plan.final_follow
        if plan.final_support>=0.:k1.support_N=plan.final_support
        if plan.final_wrist_wn>0.:k1.wrist_wn=plan.final_wrist_wn
        if plan.final_ball_wn>0.:k1.ball_wn=plan.final_ball_wn
        if plan.final_ball_weight>0.:k1.ball=plan.final_ball_weight
        if plan.final_hz>0.:g1.hz=plan.final_hz
        if plan.final_fb_y>0.:k1.lateral_ball_wn=plan.final_fb_y
        if plan.final_px>0.:g1.px=plan.final_px
        if plan.final_pz>0.:g1.pz=plan.final_pz
        if plan.final_bx>0.:g1.bx=plan.final_bx
        if plan.final_sphere_aim>0.:k1.sphere_aim=plan.final_sphere_aim
        if plan.final_fy>0.:
            g1.sway*=plan.final_fy/g1.fy
            g1.fy=plan.final_fy
        g1.sway*=plan.final_sway_ratio
        if plan.final_sphere_sway>0.:g1.sphere_sway=plan.final_sphere_sway
        self.nominal=replace(self.scene)
        self.k0=k0;self.k1=k1
        self.kchanges=interp_fields(k0,k1)
        self.k=replace(k0)
        self.ref=RampReference(plan,self.surface,self.nominal,g0,g1)
        # The physical model includes the entire long ramp and one immutable
        # gravity vector. The independent replica is only for inverse dynamics.
        self.m=physics or make_ramp(self.scene,self.surface,tile9=plan.tile9)
        self.world_gravity=self.m.opt.gravity.copy()
        self.replica=make(self.nominal)
        self.ctl=Controller(self.replica,self.nominal,g0,self.k,self.ref)
        self.ctl.jc=np.empty((3,self.replica.nv))
        if not 0.<plan.arm_ratio<=1.:raise ValueError("Arm torque allowance outside physical range.")
        self.ctl.tmin=self.ctl.tmin.copy()
        self.ctl.tmax=self.ctl.tmax.copy()
        self.ctl.tmin[15:]*=plan.arm_ratio
        self.ctl.tmax[15:]*=plan.arm_ratio
        if plan.model_ball_weight:self.ctl.rolling_frame=self.rolling_frame
        self.est=self.ctl.init()
        self.init_err=self.ctl.init_err
        self.qref0=self.ctl.qref.copy()
        temp=Controller(self.replica,self.nominal,g1,self.k,Walker(g1,self.nominal))
        temp.init()
        self.qref1=temp.qref.copy()
        self.d=mj.MjData(self.m)
        self.d.qpos[:]=self.est.qpos
        self.d.ctrl[:]=self.est.ctrl
        mj.mj_forward(self.m,self.d)
        self.labels=contact_labels(self.m,self.surface)
        self.sites=[self.m.site(s+'_'+k).id for k in ('sole','palm') for s in ('left','right')]

    def rolling_frame(self,bpos,bvel):
        f=self.plan.model_ball_weight
        r=self.ref
        delta=f*(r.beta-r.alpha)
        B=ry(-delta)
        speed=B[:,0]@bvel
        curve=f*self.surface.curvature(r.sb)
        return B[:,:2].T,B[:,2],curve*speed**2/(1.-self.scene.R*curve)

    def action(self,t):
        d,e,m,ref,ctl=self.d,self.est,self.replica,self.ref,self.ctl
        ref.set_origin(t)
        if self.plan.align_feet:ctl.foot_R=ref.foot_R
        mix_fields(self.k,self.kchanges,ref.h)
        ctl.qref[:]=weighted(self.qref0,self.qref1,ref.h)
        e.qpos[:]=d.qpos;e.qvel[:]=d.qvel
        if ref.alpha!=0.:
            quat=qy(ref.alpha)
            for pos,vel in [(0,0),(36,35)]:
                e.qpos[pos:pos+3]=ref.local(d.qpos[pos:pos+3])
                mj.mju_mulQuat(e.qpos[pos+3:pos+7],quat,d.qpos[pos+3:pos+7])
                e.qvel[vel:vel+3]=ref.Q.T@d.qvel[vel:vel+3]
        mj.mj_fwdPosition(m,e)
        mj.mj_fwdVelocity(m,e)
        # Correct the gravity bias of this controller replica in local axes,
        # without any write to the gravity of the simulated world.
        g_local=ref.Q.T@self.world_gravity
        ctl.grav_bias=ctl.mass*(m.opt.gravity-g_local) if ref.alpha!=0. else None
        self.nominal.slope=self.grade.initial_deg+math.degrees(ref.alpha)
        return ctl.action(e,t)

    def run(self,end=None,stride=1,verbose=0):
        m,d,ref=self.m,self.d,self.ref
        dt=self.scene.dt
        logs=[]
        if end is None:end=ref.end
        start=time.time()
        for j in range(round(end/dt)):
            t=j*dt
            if j%stride==0:
                mj.mj_forward(m,d)
                d.ctrl[:]=self.action(t)
            mj.mj_forward(m,d)
            pad=np.zeros((2,9 if self.plan.tile9 else 7));sole=np.zeros((2,2))
            F,M,active,bad=contact_metrics(m,d,pad,self.labels,self.sites,sole)
            rec=dict(self.ctl.log)
            rec['base']=ref.world(rec['base'])
            rec['bref']=ref.world(rec['bref'])
            rec.update(t=t,qpos=d.qpos.copy(),qvel=d.qvel.copy(),F=F,M=M,act=active,
                       bad=sum(a[1] for a in bad),pad_N=pad,sole_metrics=sole,
                       station=ref.s,ball_station=ref.sb,
                       grade=self.grade.initial_deg+math.degrees(ref.alpha),
                       grade_ball=self.grade.initial_deg+math.degrees(ref.beta),blend=ref.h)
            logs.append(rec)
            if verbose and j%verbose==0:
                print(round(t,2),np.round([ref.s,rec['grade'],rec['grade_ball'],*(d.qpos[36:39]-rec['bref']),
                     *(d.qpos[:3]-rec['base']),rec['err'],rec['bad']],4),flush=True)
            mj.mj_step(m,d)
            if ref.local(d.qpos[:3])[2]<.47 or abs(d.qpos[1])>.28 or not np.isfinite(d.qpos).all():break
        if not np.array_equal(m.opt.gravity,self.world_gravity):raise AssertionError('Gravity changed')
        if np.any(d.xfrc_applied) or np.any(d.qfrc_applied):raise AssertionError('External force arrays nonzero')
        self.elapsed=time.time()-start
        return {k:np.asarray([r[k] for r in logs]) for k in logs[0]}

    def save(self,tag,s,stride=1):
        q=s['qpos']
        a=self.surface
        p0=a.project(q[0,36:39]);pend=a.project(self.d.qpos[36:39])
        progress=pend-p0
        gap=a.gap(q[:,36:39],self.scene.R)
        roll=q[:,36]
        load=s['pad_N'].sum(axis=2)
        sol=s['sole_metrics']
        low=self.m.jnt_range[1:30,0];hi=self.m.jnt_range[1:30,1]
        margin=np.minimum(q[:,7:36]-low,hi-q[:,7:36])
        result=dict(duration_s=float(self.d.time),wall_s=self.elapsed,contact_arc_m=progress,
                    delta_x_m=float(self.d.qpos[36]-q[0,36]),
                    height_gain_m=float(-self.world_gravity@(self.d.qpos[36:39]-q[0,36:39])/9.81),
                    grade_end_deg=float(s['grade'][-1]),grade_ball_end_deg=float(s['grade_ball'][-1]),
                    max_abs_y_m=float(np.max(abs(q[:,37]))),rollback_x_m=float(np.max(np.maximum.accumulate(roll)-roll)),
                    max_extra_N=float(np.max(s['bad'])),max_gap_mm=float(np.maximum(gap.max(),0.)*1000),
                    gap_fraction=float(np.mean(gap>=0.)),max_depth_mm=float(-gap.min()*1000.),
                    sole_slip=float(sol[...,1].sum()/max(1.e-6,sol[...,0].sum())),
                    max_palm_N=float(np.max(load)),unloaded_fraction=float(np.mean(load.max(axis=1)<10)),
                    limit_margin_rad=float(margin.min()),end_speed=float(np.max(abs(s['qvel'][-250:,35]))))
        meta=dict(method='ramp',scene=asdict(self.scene),grade=asdict(self.grade),plan=asdict(self.plan),
                  gait=asdict(self.ref.a),gait_end=asdict(self.ref.b),gains=asdict(self.k0),gains_end=asdict(self.k1),
                  geometry=a.quality(),version=mj.__version__,step_s=stride*self.scene.dt,results=result,
                  gravity=self.world_gravity.tolist(),qhash=hashlib.sha256(q.tobytes()).hexdigest())
        print(tag,json.dumps(result),flush=True)
        if tag:
            OUT.mkdir(exist_ok=True)
            if (OUT/f'{tag}.npz').exists():raise FileExistsError(tag)
            np.savez_compressed(OUT/f'{tag}.npz',**s,meta=json.dumps(meta))
            (OUT/f'{tag}.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
        return meta

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('--duration',type=float)
    p.add_argument('--low',default='balanced12');p.add_argument('--high',default='steep15')
    p.add_argument('--cycles',type=int,default=42);p.add_argument('--verbose',type=int,default=0)
    p.add_argument('--chords',type=int,default=24)
    p.add_argument('--stride',type=int,default=1)
    args=p.parse_args()
    sim=Runner(RampPlan(low=args.low,high=args.high,cycles=args.cycles),Grade(chords=args.chords))
    sim.save(args.tag,sim.run(args.duration,args.stride,args.verbose),args.stride)
