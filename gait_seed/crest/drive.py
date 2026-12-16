"""Continuous two-slope push with a convex crest and a physical level plateau.

The analytical WBC runs against a locally expressed 29-DoF replica. Only
the position targets reach the actual model, in a single world under fixed
gravity. The crest and the deck remain active for the entire episode.
"""
from summit import *
import argparse,hashlib
from deck import flat_options
from steep import designs,calibrated,build
from scene import make as control_model
from ramp import RampReference,interp_fields,mix_fields,weighted,Runner
from walk import Walker,Controller,clock,phase_blend,swing_path

@dataclass(frozen=True)
class Crossing:
    angle:float=12.
    initial:float=12.
    apex:float=2.5
    bend:float=3.
    deck_goal:float=.62
    hold:float=3.25
    low_speed:float=.265
    climb_speed:float=.22
    flat:int=8
    shift:float=0.
    predict:float=.48
    flex:float=.25
    lateral:float=.55
    horizon:float=0.
    foot_gain:float=1.
    height:float=1.
    top:str='arc'
    facets:int=192
    incoming_chords:int=16
    ccd:float=1.e-6
    mass:float=30.
    plateau_force:float=18.
    plateau_follow:float=.90

def hill(p):
    return Hill(initial_deg=p.initial,high_deg=p.angle,apex=p.apex,bend=p.bend,
                chords=p.incoming_chords,facets=p.facets,top=p.top,ccd=p.ccd)

def template(p,cycles):
    if p.angle==18.:ext=designs('aim18')[1]
    elif p.angle==17.:ext=replace(designs('waist17')[1],lateral_aim=p.lateral,low_force=36.)
    elif p.angle<=15.:ext=replace(calibrated(15.),grade=p.angle,low_force=36.)
    else:ext=replace(calibrated(p.angle),low_force=36.,lateral_aim=p.lateral,force_N=36.)
    return replace(ext,cycles=cycles,mass=p.mass,hold_s=p.hold,speed=p.climb_speed,low_speed=p.low_speed,
                   chords=p.incoming_chords,palm_height_adapt=p.height)

def duration_cycles(p):
    dest=p.apex+p.bend+p.deck_goal
    if p.initial==p.angle:u=dest/p.climb_speed
    else:
        u=.8/p.low_speed+2.*(5.35-.8)/(p.low_speed+p.climb_speed)+(dest-5.35)/p.climb_speed
    if p.horizon>0.:u=p.horizon
    return int(math.ceil(u/.76))

def smooth_clip(x,width):
    # C1 cap of the linear angle ramp near both ends, in station units.
    if width<=0.:return min(1.,max(0.,x))
    if x<=-width:return 0.
    if x<width:return (x+width)**2/(4.*width)
    if x<1.-width:return x
    if x<1.+width:return 1.-(1.+width-x)**2/(4.*width)
    return 1.

class CrossingReference(RampReference):
    def __init__(self,sim,p,surface,g0,g1,g2):
        self.p=p;self.c=g2
        self.top_changes=interp_fields(g1,g2)
        super().__init__(sim.plan,surface,sim.nominal,g0,g1)

    def progress(self,s):
        if self.surface.simple:return 1.
        r=self.surface.lower;w=self.plan.ball_weight
        return ((1.-w)*r.angle(s)+w*r.angle(s+1.4))/r.delta

    def flattening(self,s):
        p=self.p
        low=(s-p.apex+p.shift)/p.bend
        a=p.flex/p.bend
        return (1.-p.predict)*smooth_clip(low,a)+p.predict*smooth_clip(low+1.4/p.bend,a)

    def update(self,g,x):
        h=self.progress(x);u=self.flattening(x)
        mix_fields(g,self.changes,h)
        if u>0. or h==1.:mix_fields(g,self.top_changes,u)
        return g

    def set_origin(self,t):
        super().set_origin(t)
        self.flat=self.flattening(self.s)
        if self.flat>0. or self.h==1.:mix_fields(self.g,self.top_changes,self.flat)

    def center(self,s,g,o,B):
        r=self.surface;z=self.cfg.R-g.bpre
        length=g.px+g.bx
        sb=s+length
        sb+=z*math.sin(r.angle(sb)-r.angle(s))
        if s>self.p.apex-1.9:
            for _ in range(2):
                location=r.point(sb,z)
                residual=length-B[:,0]@(location-o)
                if abs(residual)<1.e-11:break
                sb+=residual/((1.-z*r.curvature(sb))*math.cos(r.angle(sb)-r.angle(s)))
        return r.point(sb,z),sb

    def at(self,t):
        u=self.travel(t);s=self.station(u)
        if s<self.p.apex-1.91 and s+1.4+self.p.shift+self.p.flex<self.p.apex:
            return super().at(t)
        r=self.surface;cfg=self.cfg
        g=self.g if t==self.current_t else self.update(replace(self.a),s)
        o,B=r.frame(s)
        T=g.step_t
        x=t-g.start-.5*g.ramp+g.sway_phase
        wave=math.sin(math.pi/T*x)*phase_blend(x+.37,.48)*phase_blend(self.duration-x+.37,.48)
        pelvis=o+B@np.array([g.px,g.sway*wave,g.pz])
        root_R=B@ry(g.ang)
        stone,sb=self.center(s,g,o,B)
        stone[1]=g.sphere_sway*wave
        z=B[:,2]@(stone-o)
        height=cfg.R-g.bpre+self.p.height*(z-cfg.R+g.bpre)
        phi0=math.asin((g.hz-g.bpre-height)/math.sqrt(cfg.R**2-g.hy**2))
        xy=math.sqrt(1.-(g.hy/cfg.R)**2)
        feet=np.zeros((2,3));pads=feet.copy();rot=np.zeros((2,3,3))
        wf=np.zeros(2);wh=np.zeros(2)
        if t==self.current_t:
            self.sb=sb;self.beta=r.angle(sb)
        for i in range(2):
            fc,z,wf[i]=swing_path(u,T,g.double,i)
            sf=self.station(fc)
            position,L=r.frame(sf)
            width=weighted(self.a.fy,self.b.fy,self.progress(sf))
            width+=(self.c.fy-self.b.fy)*self.flattening(sf)
            feet[i]=position+L@np.array([0.,(1-2*i)*width,-g.zpre+z*g.foot_clear])
            if t==self.current_t:self.foot_R[i]=self.Q.T@L
            pc,zh,wh[i]=swing_path(u-g.phase_delay,T,g.hand_ds,i)
            phi=phi0+g.recover*(self.station(u-g.phase_delay)-self.station(pc))/cfg.R
            nx,ny,nz=xy*math.cos(phi),(2*i-1)*g.hy/cfg.R,-xy*math.sin(phi)
            n=np.array([nx,ny,nz]);ax=np.array([-ny,nx,0.])/math.hypot(nx,ny)
            R=np.column_stack([n,ax,[-nz*ax[1],nz*ax[0],nx*ax[1]-ny*ax[0]]])
            rot[i]=self.Q.T@B@R
            pads[i]=stone-B@n*(cfg.R-g.xpre+zh*g.hand_clear)
        return self.local(pelvis),self.Q.T@root_R,self.local(stone),self.local(feet),self.local(pads),rot,wf,wh

def level(p,g0,k0):
    e=flat_options()[p.flat]
    g=replace(g0,px=e.px,pz=e.pz,ang=e.pitch,waist=e.waist,bx=e.bx,fy=e.fy,hz=e.hand_z,hy=e.hand_y,
              speed=p.climb_speed,sway=g0.sway*e.fy/g0.fy*e.feet_sway*p.foot_gain,sphere_sway=e.sphere_sway,
              foot_clear=e.foot_height,phase_delay=e.phase_delay,hand_ds=e.hand_ds)
    k=replace(k0,follow_pos=p.plateau_follow,support_N=p.plateau_force,ball_wn=e.x_wn,lateral_ball_wn=e.y_wn,
              ball_y_weight=e.y_weight,lift_ratio=e.lift,mu_foot=e.traction,mu_diag=e.diagonal,
              yaw_mix=e.yaw_mix,lateral_aim=e.lateral_aim,lateral_aim_d=e.lateral_aim_d,bias_steer=0.)
    return g,k

def prepare(p,reference=CrossingReference,adjust=None):
    h=hill(p);surf=Summit(h)
    cycles=duration_cycles(p)
    ext=template(p,cycles)
    if p.initial!=12. and p.initial!=p.angle:raise ValueError('First use a 12-degree approach or a single grade.')
    sim=build(replace(ext,grade=15.) if p.angle==12. else ext,flat=surf.simple and p.angle!=12.)
    g0,g1,k0,k1=sim.ref.a,sim.ref.b,sim.k0,sim.k1
    if surf.simple:
        if p.angle==12.:g1=replace(g0);k1=replace(k0)
        g0=replace(g1,speed=p.climb_speed);g1=replace(g0)
        k0=replace(k1);sim.plan=replace(sim.plan,speed_low=p.climb_speed)
    sim.scene=replace(configuration(h),mass=p.mass);sim.nominal=replace(sim.scene)
    sim.surface=surf;sim.grade=replace(sim.grade,initial_deg=h.initial_deg,final_deg=h.high_deg)
    sim.m=make(surf,sim.scene);sim.world_gravity=sim.m.opt.gravity.copy()
    sim.replica=control_model(sim.nominal)
    g2,k2=level(p,g0,k0)
    if adjust is not None:g0,g1,k0,k1=adjust(sim,p,g0,g1,k0,k1)
    sim.ref=reference(sim,p,surf,g0,g1,g2)
    sim.k0=k0;sim.k1=k1;sim.k2=k2;sim.k=replace(k0)
    sim.kchanges=interp_fields(k0,k1);sim.upper_changes=interp_fields(k1,k2)
    old=sim.ctl
    sim.ctl=Controller(sim.replica,sim.nominal,g0,sim.k,sim.ref)
    sim.ctl.tmin=old.tmin.copy();sim.ctl.tmax=old.tmax.copy()
    sim.ctl.jc=np.empty((3,sim.replica.nv));sim.ctl.rolling_frame=sim.rolling_frame
    sim.est=sim.ctl.init();sim.init_err=sim.ctl.init_err;sim.qref0=sim.ctl.qref.copy()
    for key,g in [('qref1',g1),('qref2',g2)]:
        tmp=Controller(sim.replica,sim.nominal,g,sim.k,Walker(g,sim.nominal))
        tmp.init();setattr(sim,key,tmp.qref.copy())
    sim.d=mj.MjData(sim.m)
    sim.d.qpos[:]=sim.est.qpos;sim.d.ctrl[:]=sim.est.ctrl;mj.mj_forward(sim.m,sim.d)
    sim.labels=labels(sim.m,surf)
    sim.sites=[sim.m.site(side+'_'+kind).id for kind in ('sole','palm') for side in ('left','right')]
    sim.default_control=sim.ctl.action
    def upper_control(d,t):
        u=sim.ref.flat
        if u>0.:
            mix_fields(sim.k,sim.upper_changes,u)
            sim.ctl.qref[:]+=u*(sim.qref2-sim.qref1)
        return sim.default_control(d,t)
    sim.ctl.action=upper_control
    return sim

def report(p,sim,trace):
    q=trace['qpos'];v=trace['qvel'];t=trace['t'];m=sim.m;dt=sim.scene.dt
    foot=trace['sole_metrics'][:,:,0].sum(axis=1)
    palm=trace['pad_N'].sum(axis=2).max(axis=1)
    slope=sim.surface;U=-sim.world_gravity/9.81
    gap=slope.gap(q[:,36:39],sim.scene.R)
    margin=np.minimum(q[:,7:36]-m.jnt_range[1:30,0],m.jnt_range[1:30,1]-q[:,7:36])
    station=slope.project(sim.d.qpos[36:39])
    actual=slope.project(sim.d.qpos[:3])
    q1=sim.d.qpos;v1=sim.d.qvel
    advance=q1[36:39]-q[0,36:39]
    goal=sim.ref.end
    deck=(q[:,36:39]-slope.last)@slope.tangent
    half=round(.5/dt)
    loaded=trace['grade_ball']>3.
    return dict(duration_s=len(t)*dt,goal_s=goal,wall_s=sim.elapsed,steps=len(t),
         complete=bool(abs(len(t)*dt-goal)<dt),ball_station_m=station,pelvis_station_m=actual,
         ball_onto_deck_m=station-slope.end,pelvis_onto_deck_m=actual-slope.end,
         final_grade_ball_deg=float(trace['grade_ball'][-1]),final_grade_feet_deg=float(trace['grade'][-1]),
         height_gain_m=float(U@advance),along_x_m=float(advance[0]),
         max_ball_lateral_m=float(abs(q[:,37]).max()),max_base_lateral_m=float(abs(q[:,1]).max()),
         final_ball_xyz_speed_max=float(np.linalg.norm(v[-half:,35:38],axis=1).max()),
         final_base_xyz_speed_max=float(np.linalg.norm(v[-half:,:3],axis=1).max()),
         final_ball_xyz=q1[36:39].tolist(),final_ball_velocity=v1[35:38].tolist(),
         final_error_x=float(q[-1,36]-trace['bref'][-1,0]),
         deck_reversal_m=float(np.max(np.maximum.accumulate(deck)-deck)),
         foot_min_N=float(foot.min()),foot_peak_N=float(foot.max()),foot_under10=int(sum(foot<10.)),
         loaded_min_hand_N=float(palm[loaded].min()) if loaded.any() else None,
         loaded_under10=int(np.sum(palm[loaded]<10.)),max_hand_N=float(palm.max()),
         unexpected_N=float(trace['bad'].max()),depth_mm=float(-1.e3*gap.min()),max_gap_mm=float(1.e3*gap.max()),
         min_joint_rad=float(margin.min()),min_knee_rad=float(q[:,[10,16]].min()),
         max_ik_error=float(sim.init_err))

def save(name,p,sim,s):
    result=report(p,sim,s)
    meta=dict(crossing=asdict(p),scene=asdict(sim.scene),hill=asdict(sim.surface.g),quality=sim.surface.quality(),
              gravity=sim.world_gravity.tolist(),version=mj.__version__,results=result,
              gait=[asdict(x) for x in (sim.ref.a,sim.ref.b,sim.ref.c)],
              gains=[asdict(x) for x in (sim.k0,sim.k1,sim.k2)],
              qhash=hashlib.sha256(s['qpos'].tobytes()).hexdigest())
    if (OUT/(name+'.npz')).exists():raise FileExistsError(name)
    np.savez_compressed(OUT/(name+'.npz'),**s,meta=json.dumps(meta))
    (OUT/(name+'.json')).write_text(json.dumps(meta,indent=2),encoding='utf8')
    (OUT/(name+'_scene.xml')).write_text(xml_for(sim.surface,sim.scene),encoding='utf8')
    print(name,json.dumps(result),flush=True)
    return meta

def run(p,name,duration=None,verbose=0):
    if (OUT/(name+'.npz')).exists():raise FileExistsError(name)
    sim=prepare(p)
    print(name,'planned',sim.ref.end,sim.ref.a,flush=True)
    s=sim.run(duration,verbose=verbose)
    return save(name,p,sim,s)

def options(parser):
    for key,val in vars(Crossing()).items():
        parser.add_argument('--'+key,type=type(val),default=val)
    parser.add_argument('tag');parser.add_argument('--duration',type=float);parser.add_argument('--verbose',type=int,default=0)

if __name__=='__main__':
    p=argparse.ArgumentParser();options(p);arg=p.parse_args()
    spec=Crossing(**{k:getattr(arg,k) for k in vars(Crossing())})
    run(spec,arg.tag,arg.duration,arg.verbose)
