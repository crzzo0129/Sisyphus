"""Same-geometry palm-only controller for the 19 degree long straight.

Use the original touchdown filter for the unretuned comparison, or the
fore/aft and lateral feedback below for the tuned palm comparison. All
changes act on references or QP limits. No state or force is injected.
"""
from tower import *

@dataclass(frozen=True)
class Landing:
    kp:float
    kd:float
    tau:float
    cap:float
    use_reserve:float
    lead:float
    trim_x:float
    nudge:float
    boost:float
    yaw:float

@dataclass(frozen=True)
class Steady:
    retreat:float
    lower:float
    diag:float
    end_relative:float=-.3
    fade:float=1.1
    take:float=0.
    release:float=53.
    off:float=57.
    start:float=43.4
    rise:float=1.8
    drive:float=0.
    early:float=0.
    settle:float=0.

def landing(sim,relay,g):
    ref=relay.ref;ctl=sim.ctl;act=ctl.action;old=ctl.ref.sample
    ey=0.;ex=0.
    def level(t):
        u=ref.u(t)
        return blend((u-ref.t0+.2)/.70)*blend((ref.t3+.45-u)/.7)

    def targets(t):
        nonlocal ey,ex
        vals,v,a=old(t)
        if not ref.window(t):return vals,v,a
        w=level(t);p=sim.est.qpos
        y=p[1]-vals[0][1];dy=sim.est.qvel[1]-v[0][1]
        x=p[0]-vals[0][0];dx=sim.est.qvel[0]-v[0][0]
        alpha=min(1.,sim.scene.dt/max(.001,g.tau))
        ey+=(y+g.kd*dy-ey)*alpha
        ex+=(x+.23*dx-ex)*alpha
        vals[3][:,1]+=np.clip(g.kp*ey,-g.cap,g.cap)*w
        vals[3][:,0]+=w*(np.clip(g.lead*ex,-.05,.05)-g.trim_x)
        return vals,v,a

    def action(d,t):
        if not ref.window(t):return act(d,t)
        k=ctl.k;state=vars(k).copy();w=level(t)
        k.ball_wn+=g.boost*w
        k.yaw_mix+=g.yaw*w
        k.lateral_aim+=g.nudge*w
        low=ctl.tmin;high=ctl.tmax
        if g.use_reserve:
            assert 0.<relay.cfg.supply<=1.
            ctl.tmin=low.copy();ctl.tmax=high.copy()
            m=sim.m
            ctl.tmin[:15]=np.maximum(low[:15],m.jnt_actfrcrange[1:16,0]*relay.cfg.supply)
            ctl.tmax[:15]=np.minimum(high[:15],m.jnt_actfrcrange[1:16,1]*relay.cfg.supply)
        try:return act(d,t)
        finally:
            ctl.tmin=low;ctl.tmax=high
            vars(k).update(state)
    ctl.ref.sample=targets;ctl.action=action

def stance(sim,relay,g):
    # Recenter the palm and sphere references on the straight. Changing
    # mu_diag here sets the QP shear envelope, leaving XML friction intact.
    ctl=sim.ctl;at=ctl.ref.sample;act=ctl.action;ref=relay.ref
    fade_end=ref.t2+g.end_relative+g.fade
    if min(g.fade,g.rise,g.off-g.release)<=0.:raise ValueError('Invalid timing.')
    def amp(t):
        u=ref.u(t)
        return blend((u-23.30)/(25.10-23.30))*blend((fade_end-u)/g.fade)
    def transition(t):
        u=ref.u(t)
        return blend((u-g.start)/g.rise)*blend((g.off-u)/(g.off-g.release))
    def targets(t):
        vals,v,a=at(t);w=amp(t);c=transition(t)
        if c:
            vals[3][:,0]-=g.take*c
            vals[0][2]-=g.settle*c
        if w:
            vals[0][2]-=w*g.lower
            vals[2][0]+=w*g.retreat
            vals[4][:,0]+=w*g.retreat
        return vals,v,a
    def action(d,t):
        w=amp(t);c=transition(t)
        if not (w or c):return act(d,t)
        k=ctl.k;old=k.mu_diag,k.ball_wn
        k.mu_diag+=g.early*c
        k.mu_diag+=g.diag*w
        k.ball_wn+=g.drive*c
        try:return act(d,t)
        finally:k.mu_diag,k.ball_wn=old
    ctl.action=action;ctl.ref.sample=targets

def setup(config):
    cfg=Relay(**config['relay']);s=Support(**config['support'])
    if not config.get('informed') or config.get('swing') or config.get('initial'):raise ValueError('Expected a known-mass relay.')
    mass=config.get('mass',30.)
    delay=config.get('stop_delay_cycles',0)
    sim,p,f,r,relay,stop,xml=scene(cfg,mass,delay,True,config.get('top','arc'),config.get('facets',192),config.get('offsets'))
    assert abs(sim.m.body('boulder').mass[0]-mass)<1.e-9
    inertia=sim.m.body('boulder').inertia
    assert np.max(abs(inertia-mass*sim.scene.R**2*sim.scene.kappa))<1.e-7
    keep_palms(sim,relay,s)
    use_original=config.get('pilot',{}).get('capture',True)
    if use_original:
        assert not config.get('lateral') and not config.get('sustain')
        lateral_capture(sim,relay)
    c=Climb(**config['climb_support']);t2=relay.ref.t2
    if not 0.<c.begin<c.full<t2+c.end_relative or c.fade<=0.:raise ValueError('Invalid climb-support timing.')
    later=Return(**config['recovery'])
    steady=Return(engage=c.begin-t2,full=c.full-t2,end_s=t2+c.end_relative,hold=0.,fade=c.fade,
        reserve=c.reserve,wn=c.wn,knee=c.knee,up=c.up,trim_y=c.trim_y,steer_y=c.steer_y,
        center_z=c.center_z,boost=c.boost)
    guards=[Home(sim,relay,phase) for phase in (later,steady)]
    FootWrench(sim,relay,s)
    if config.get('preload'):LeanIn(sim,relay,config['preload'])
    if not use_original:
        landing(sim,relay,Landing(**config['lateral']))
        if config.get('sustain'):stance(sim,relay,Steady(**config['sustain']))
    return sim,p,f,r,relay,stop,xml,guards

def run(name,config,verbose=0,until=None):
    if (OUT/(name+'.npz')).exists() or (OUT/(name+'.json')).exists():raise FileExistsError(name)
    sim,p,f,r,relay,stop,xml,guards=setup(config)
    a,reason,bad=integrate(sim,until,verbose=verbose)
    values=stats(sim,a);pair=a['sole_metrics'][:,:,0].sum(axis=1)
    mask=a['sole_cap_N']>0.;planned=a['sol'][:,[37,43]]
    values.update(force_peak_N=float(pair.max()),peak_time_s=float(a['t'][pair.argmax()]),
        above_700=int(np.sum(pair>700.)),max_cap_error_N=float((planned[mask]-a['sole_cap_N'][mask]).max(initial=0.)))
    info=report(p,sim,a)
    meta=dict(crossing=asdict(p),nominal_mass=sim.nominal.mass,stop_delay_cycles=config.get('stop_delay_cycles',0),
        scene=asdict(sim.scene),hill=asdict(sim.surface.g),gravity=sim.world_gravity.tolist(),
        relay=asdict(relay.cfg),support=config['support'],score=values,events=bad,reason=reason,finish=asdict(f),recovery=asdict(r),
        choice=stop.est.choice if stop else None,version=mj.__version__,gait=[asdict(g) for g in [sim.ref.a,sim.ref.b,sim.ref.c]],
        gains=[asdict(k) for k in [sim.k0,sim.k1,sim.k2]],results=info,qhash=hashlib.sha256(a['qpos'].tobytes()).hexdigest(),
        late_balance=config['recovery'],climb_support=config['climb_support'],offsets=config['offsets'],preload=config.get('preload'))
    meta.update(palms_only=True,palm_capture=True,pilot=config.get('pilot',{'capture':True}))
    for key in ('lateral','sustain'):
        if key in config:meta[key]=config[key]
    print(name,reason,values,bad,flush=True)
    np.savez_compressed(OUT/(name+'.npz'),**a,meta=json.dumps(meta))
    (OUT/(name+'_scene.xml')).write_text(xml,encoding='utf8')
    (OUT/(name+'.json')).write_text(json.dumps(meta,indent=2),encoding='utf8')
    return values

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('--config',type=Path,required=True)
    p.add_argument('--verbose',type=int,default=0);p.add_argument('--end',type=float)
    p.add_argument('--trace-only',action='store_true')
    a=p.parse_args();OUT.mkdir(exist_ok=True)
    run(a.tag,json.loads(a.config.read_text(encoding='utf8')),a.verbose,a.end)
    if not a.trace_only and a.end is None:
        from relay_full import validate
        from relay_impact import evaluate
        validate(a.tag)
        evaluate(a.tag)
        from axis_check import diagnose
        diagnose(a.tag,a.tag+'_normals')
