"""Additional grade templates on top of the frozen 12-to-15-degree demo.

Higher-grade trials are kept separate so their real geometry, controller and
position history can be checked without changing the original recipe.
"""
from dataclasses import dataclass,asdict,replace
from concurrent.futures import ProcessPoolExecutor
import argparse,itertools,json,time
import numpy as np
import mujoco as mj
from demo import recipe
from ramp import Runner,RampReference,Controller,Walker,interp_fields,OUT
from terrain import Grade,Surface
from scene import Scene

@dataclass(frozen=True)
class Extension:
    grade:float=18.
    mass:float=30.
    cycles:int=46
    hand_z:float=.693
    hand_y:float=.153
    bx:float=1.238
    px:float=.2975
    pz:float=.682
    pitch:float=.59
    waist:float=.28
    speed:float=.155
    fy:float=.09
    feet_sway:float=1.
    sphere_sway:float=.0052
    foot_height:float=.015
    finger_follow:float=.85
    force_N:float=32.
    x_wn:float=6.
    y_wn:float=5.
    y_weight:float=3.8
    lift:float=.03
    lift_cost:float=.06
    traction:float=.775
    diagonal:float=.605
    yaw_mix:float=9.
    ankle_guard:float=24.
    ankle_margin:float=.022
    knee_guard:float=18.
    knee_min:float=.16
    wrist_wn:float=65.
    arm_ratio:float=.94
    phase_delay:float=.025
    hand_ds:float=.144
    recover:float=.95
    hand_clear:float=.018
    ball_weight:float=.56
    palm_height_adapt:float=1.
    transition_length:float=3.2
    transition_start:float=2.15
    chords:int=16
    hold_s:float=2.75
    head_guard:float=0.
    head_margin:float=.03
    trim_ang:float=0.
    trim_base:float=0.
    bias_steer:float=0.
    thrust_steer:float=0.
    lateral_aim:float=0.
    lateral_aim_d:float=0.
    follow_vel:float=0.
    double:float=.14
    x_weight:float=2.
    waist_ratio:float=1.
    leg_ratio:float=1.
    lateral_cost:float=0.
    low_force:float=-1.
    low_follow:float=-1.
    low_speed:float=.265

def calibrated(deg):
    u=(deg-15.)/3.
    w=lambda x,y:x+u*(y-x)
    return Extension(grade=deg,hand_z=w(.735,.693),bx=w(1.22,1.238),px=w(.263,.2975),
                     pz=w(.691,.682),pitch=w(.49,.59),speed=w(.19,.155),fy=w(.08,.09),
                     sphere_sway=w(.004475206611570248,.0052),foot_height=w(.018,.015),
                     y_weight=w(3.3,3.8),lift=w(0.,.03),traction=w(.72,.775),
                     diagonal=w(.58,.605),yaw_mix=w(10.,9.),ankle_margin=w(.02,.022))

def build(ext,flat=False):
    base,initial=recipe()
    p=ext
    plan=replace(base,cycles=p.cycles,hold_s=p.hold_s,arm_ratio=p.arm_ratio,
                 speed_low=p.speed if flat else p.low_speed,speed_high=p.speed,
                 final_px=p.px,final_pz=p.pz,final_follow=p.finger_follow,final_support=p.force_N,
                 final_bx=p.bx,final_hz=p.hand_z,final_fy=p.fy,final_sway_ratio=p.feet_sway,
                 final_wrist_wn=p.wrist_wn,final_sphere_sway=p.sphere_sway,final_ball_wn=p.x_wn,
                 final_lateral_weight=p.y_weight,final_fb_y=p.y_wn,final_yaw_mix=p.yaw_mix,
                 ball_weight=p.ball_weight,palm_height_adapt=p.palm_height_adapt,
                 speed_begin=p.transition_start-1.35,speed_end=p.transition_start+p.transition_length)
    profile=replace(initial,start=p.transition_start,length=p.transition_length,chords=p.chords,
                    final_deg=p.grade)
    if flat:
        profile=replace(profile,initial_deg=p.grade,final_deg=p.grade+3.,start=10.,high=18.)
    from tiled_palm import CALIBRATED_TAU
    scene=Scene(slope=profile.initial_deg,mass=p.mass,self_collision=True,pad_tau=CALIBRATED_TAU,
                ball_imp=.90,ball_tau=.016)
    sim=Runner(plan,profile,scene)
    g1=replace(sim.ref.b,ang=p.pitch,waist=p.waist,hy=p.hand_y,foot_clear=p.foot_height,
               phase_delay=p.phase_delay,hand_ds=p.hand_ds,recover=p.recover,hand_clear=p.hand_clear,
               double=p.double)
    k1=replace(sim.k1,lift_ratio=p.lift,f_tangent=p.lift_cost,mu_foot=p.traction,mu_diag=p.diagonal,
               ankle_guard=p.ankle_guard,ankle_margin=p.ankle_margin,knee_guard=p.knee_guard,knee_min=p.knee_min,
               thrust_steer=p.thrust_steer,bias_steer=p.bias_steer,lateral_aim=p.lateral_aim,
               lateral_aim_d=p.lateral_aim_d,follow_vel=p.follow_vel,ball=p.x_weight,f_lateral=p.lateral_cost)
    g0=replace(g1) if flat else sim.ref.a
    k0=replace(k1) if flat else sim.k0
    if not flat and p.low_force>=0.:k0=replace(k0,support_N=p.low_force)
    if not flat and p.low_follow>=0.:k0=replace(k0,follow_pos=p.low_follow)
    sim.k0=k0;sim.k1=k1
    sim.kchanges=interp_fields(k0,k1);sim.k=replace(k0)
    sim.ref=RampReference(plan,sim.surface,sim.nominal,g0,g1)
    sim.ctl=Controller(sim.replica,sim.nominal,g0,sim.k,sim.ref)
    if p.trim_ang or p.trim_base:
        from steep_control import TransitionPosture
        sim.ref=TransitionPosture(plan,sim.surface,sim.nominal,g0,g1,extension=p)
        sim.ctl.ref=sim.ref
    if p.head_guard:
        from steep_control import HeadClearance
        sim.ctl=HeadClearance(sim.replica,sim.nominal,g0,sim.k,sim.ref,extension=p)
    sim.ctl.jc=np.empty((3,sim.replica.nv));sim.ctl.rolling_frame=sim.rolling_frame
    sim.ctl.tmin=sim.ctl.tmin.copy();sim.ctl.tmax=sim.ctl.tmax.copy()
    sim.ctl.tmin[15:]*=p.arm_ratio;sim.ctl.tmax[15:]*=p.arm_ratio
    if not 0.<min(p.waist_ratio,p.leg_ratio)<=max(p.waist_ratio,p.leg_ratio)<=1.:
        raise ValueError('Controller torque envelopes must fit the physical actuator ranges.')
    sim.ctl.tmin[:12]*=p.leg_ratio;sim.ctl.tmax[:12]*=p.leg_ratio
    sim.ctl.tmin[12:15]*=p.waist_ratio;sim.ctl.tmax[12:15]*=p.waist_ratio
    sim.est=sim.ctl.init()
    sim.init_err=sim.ctl.init_err
    sim.qref0=sim.ctl.qref.copy()
    temp=Controller(sim.replica,sim.nominal,g1,sim.k,Walker(g1,sim.nominal))
    temp.init()
    sim.qref1=temp.qref.copy()
    sim.d=mj.MjData(sim.m);sim.d.qpos[:]=sim.est.qpos;sim.d.ctrl[:]=sim.est.ctrl
    mj.mj_forward(sim.m,sim.d)
    return sim

def trial(job):
    tag,ext,flat,duration,keep,*args=job
    stride=args[0] if args else 1
    sim=build(ext,flat)
    s=sim.run(duration,stride=stride)
    meta=sim.save(tag if keep else None,s,stride=stride)
    result=dict(meta['results'])
    f=s['sole_metrics'][:,:,0].sum(axis=1)
    q=s['qpos'];m=sim.m
    margin=np.minimum(q[:,7:36]-m.jnt_range[None,1:30,0],m.jnt_range[None,1:30,1]-q[:,7:36])
    j=int(margin.min(axis=0).argmin())
    N=s['pad_N'].sum(axis=2)
    rated=m.jnt_actfrcrange[1:30]
    planned=np.maximum(s['tau']/rated[:,0],s['tau']/rated[:,1])
    result.update(planned_max_ratio=float(planned.max()),planned_limit_frames=int(np.sum((planned>=1.-1.e-8).any(axis=1))),
                  stronger_min_N=float(N.max(axis=1).min()),foot_min_N=float(f.min()),foot_max_N=float(f.max()),initial_ik_error=float(sim.init_err),
                  min_knee_rad=float(q[:,[10,16]].min()),min_ankle=float(q[:,[11,17]].min()),
                  critical_joint=m.joint(j+1).name,
                  swing_contact_fraction=float(np.sum((s['w_hand']<1.e-6)*N)/max(1.e-8,N.sum())),
                  yaw_abs_max=float(np.max(abs(q[:,6]))*114.59156),
                  final_error_xy=(q[-1,36:38]-s['bref'][-1,:2]).tolist())
    if keep:
        meta['extension']=asdict(ext)
        meta['flat_screen']=flat
        meta['results']=result
        (OUT/f'{tag}.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    return tag,asdict(ext),result

def designs(label):
    if label=='first':
        return [calibrated(d) for d in (17.,18.)]
    if label=='traction18':
        a=designs('push18')[0]
        return [replace(a,yaw_mix=m,lateral_aim=y,lateral_aim_d=d,finger_follow=f,
                        bias_steer=8.,thrust_steer=0.,low_force=36.,waist_ratio=.965)
                for m,y,d,f in [(6.,.20,0.,.95),(7.,.34,0.,.95),(6.,0.,0.,.93),(5.,.30,.05,1.01),(7.5,.28,0.,.92)]]
    if label=='aim18':
        a=designs('push18')[0]
        return [replace(a,lateral_aim=y,lateral_aim_d=d,finger_follow=f,bias_steer=b,thrust_steer=x,
                        low_force=36.,waist_ratio=.965)
                for y,d,f,b,x in [(.4,.05,.97,8.,0.),(.55,.10,.90,8.,0.),(.32,.0,1.06,0.,0.),
                                    (.55,.0,.92,8.,0.),(.28,.04,1.,7.,6.),(.4,-.04,.95,8.,0.)]]
    if label=='narrow18':
        b=designs('middle')[0]
        a=replace(b,waist_ratio=.97,arm_ratio=.98,x_wn=7.65,y_wn=6.2,x_weight=2.4,
                  force_N=40.,finger_follow=.90,hand_ds=.150,low_force=36.,low_follow=1.14)
        return [replace(a,hand_y=hy,sphere_sway=hy*.033,lateral_cost=.01,lift_cost=cost,lift=lift,
                        hand_z=z,bias_steer=bias,thrust_steer=thrust)
                for hy,cost,lift,z,bias,thrust in [(.125,.15,.12,.724,0.,0.),(.128,.24,.145,.715,6.,4.),
                      (.132,.10,.10,.725,9.,6.),(.14,.18,.13,.712,0.,0.)]]
    if label=='push18':
        b=designs('middle')[0]
        a=replace(b,waist_ratio=.97,arm_ratio=.981,x_wn=8.,y_wn=6.2,
                  force_N=40.,finger_follow=.90,hand_ds=.152)
        return [replace(a,bias_steer=l,thrust_steer=x,lateral_aim=y,x_weight=w,hand_z=z)
                for l,x,y,w,z in [(7.,6.,0.,2.5,.726),(10.,9.,0.,3.,.718),(13.,10.,.10,2.5,.735),
                                   (7.,6.,-.15,2.6,.725),(4.,3.,0.,3.25,.735),(0.,0.,0.,3.,.727)]]
    if label=='waist17':
        c=designs('tune17')[1]
        return [replace(c,waist_ratio=w) for w in (.97,.94,.91)]
    if label=='minor':
        c=replace(designs('tune17')[1],waist_ratio=.96)
        return [replace(c,grade=grade) for grade in (17.25,17.5,17.75,18.)]
    if label=='middle':
        a=replace(designs('tune17')[1],grade=18.,traction=.773,diagonal=.61)
        return [replace(a,px=x,pz=z,pitch=t,bx=b,hand_z=h,lift=l,finger_follow=f)
                for x,z,t,b,h,l,f in [
                 (.293,.682,.57,1.236,.718,.075,.86),
                 (.295,.681,.575,1.236,.707,.08,.86),
                 (.298,.681,.58,1.24,.722,.08,.92),
                 (.298,.681,.58,1.24,.718,.115,.85),
                 (.294,.681,.575,1.232,.726,.06,.93),
                 (.30,.681,.566,1.236,.718,.125,.85)]]
    if label=='steer':
        a=designs('middle')[0]
        return [replace(a,bias_steer=b,thrust_steer=x,lateral_aim=y,lateral_aim_d=d)
                for b,x,y,d in [(0.,0.,0.,0.),(5.,4.,0.,0.),(10.,8.,0.,0.),(16.,12.,0.,0.),
                               (0.,0.,.25,.02),(0.,0.,-.25,-.02),(5.,4.,.1,.01),(5.,4.,-.1,-.01)]]
    if label=='guard':
        a=designs('tune1')[0]
        return [replace(a,head_guard=20.,head_margin=.03),
                replace(a,trim_ang=.075,head_guard=18.),
                replace(a,trim_ang=.09,trim_base=.005),
                replace(a,trim_ang=.04,head_guard=24.,head_margin=.022,force_N=39.)]
    if label=='transition':
        a=designs('tune1')[0]
        return [replace(a,transition_length=4.5,chords=22,cycles=52),
                replace(a,ball_weight=.39),
                replace(a,ball_weight=.69),
                replace(a,transition_length=5.25,chords=26,cycles=56)]
    if label=='tune17':
        b=calibrated(17.)
        return [replace(b,lift=.09,x_wn=7.,y_wn=5.65),
                replace(b,lift=.06,x_wn=7.5,y_wn=6.,force_N=36.,hand_z=.718),
                replace(b,lift=.115,x_wn=6.5,y_wn=5.35,force_N=36.,finger_follow=.94)]
    if label=='tune1':
        a=calibrated(18.)
        b=replace(calibrated(17.),grade=18.)
        return [replace(a,lift=.10,finger_follow=1.05,x_wn=7.,y_wn=6.3),
                replace(b,lift=.09,x_wn=7.,y_wn=6.3,traction=.773),
                replace(a,lift=.135,finger_follow=.65,x_wn=7.5,y_wn=6.3,hand_z=.708,force_N=38.),
                replace(b,lift=.12,x_wn=7.,y_wn=6.3,traction=.773,pitch=.57,px=.296,pz=.681,force_N=37.)]
    if label=='start':
        return [replace(calibrated(18.),hand_z=h,px=x,finger_follow=f,lift=L)
                for h,x,(f,L) in itertools.product([.685,.705],[.292,.301],[(.55,.07),(.85,.03),(1.05,.1)])]
    raise KeyError(label)

def sweep(label,name,flat=False,duration=None,workers=2,keep=True,stride=1,indices=None):
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/f'{name}.jsonl'
    if path.exists():raise FileExistsError(path)
    jobs=[(f'{name}_{i:02d}',p,flat,duration,keep) for i,p in enumerate(designs(label)) if indices is None or i in indices]
    jobs=[j+(stride,) for j in jobs]
    with path.open('w',encoding='utf8') as f,ProcessPoolExecutor(workers) as pool:
        for item in pool.map(trial,jobs):
            f.write(json.dumps(item)+'\n');f.flush()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('series');p.add_argument('name')
    p.add_argument('--flat',action='store_true');p.add_argument('--duration',type=float)
    p.add_argument('--workers',type=int,default=2);p.add_argument('--summary-only',action='store_true')
    p.add_argument('--stride',type=int,default=1)
    p.add_argument('--indices',type=int,nargs='+')
    a=p.parse_args()
    sweep(a.series,a.name,a.flat,a.duration,a.workers,not a.summary_only,a.stride,a.indices)
