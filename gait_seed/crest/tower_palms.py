"""Same-physics palm comparator for the long loaded climb.

Keep both palm pads and the chest collision capsule. Omit the exchange
controller and optionally transfer its landing-target correction to the
two-palm controller. The steady climb guard, return guard and support
wrench regularization retain the relay settings. Any real chest contact
disqualifies the two-palm experiment.
"""
from tower import *

@dataclass(frozen=True)
class Pilot:
    capture:bool=True
    longitudinal:float=0.
    fore_trim:float=0.
    shift_x:float=0.
    shift_z:float=0.
    lateral:float=0.
    increase:float=0.
    lift:float=0.
    load:float=0.
    follow:float=0.

def controller(sim,relay,c):
    r=relay.ref;g=relay.cfg;ctl=sim.ctl
    if c.capture:lateral_capture(sim,relay)
    if not any([c.longitudinal,c.fore_trim,c.shift_x,c.shift_z,c.lateral,c.increase,c.lift,c.load,c.follow]):return
    old=ctl.ref.sample;act=ctl.action;err=0.
    def targets(t):
        nonlocal err
        vals,v,a=old(t)
        if not r.window(t):return vals,v,a
        u=r.u(t);w=r.phase(u)
        if c.longitudinal:
            x=sim.est.qpos[0]-vals[0][0]+g.fore_v*(sim.est.qvel[0]-v[0][0])
            err+=(x-err)*min(1.,sim.scene.dt/max(.001,g.fore_tau))
            first=np.clip(g.fore*err-g.trim,-g.fore_max,g.fore_max)*w
            lead=g.ramp_fwd*blend((u-r.t1+.35)/1.5)+g.after_fwd*blend((u-r.t2+.35)/1.)
            vals[3][:,0]+=c.longitudinal*(first-lead*blend((r.t3-u)/1.5))
        vals[3][:,0]-=c.fore_trim*w
        vals[0][0]+=c.shift_x*w;vals[0][2]+=c.shift_z*w
        return vals,v,a
    def run(d,t):
        if not r.window(t):return act(d,t)
        k=ctl.k;state=vars(k).copy();w=r.phase(r.u(t))
        for key,inc in [('lateral_aim',c.lateral),('ball_wn',c.increase),('lift_ratio',c.lift),
                        ('support_N',c.load),('follow_pos',c.follow)]:
            setattr(k,key,getattr(k,key)+w*inc)
        try:return act(d,t)
        finally:vars(k).update(state)
    ctl.ref.sample=targets;ctl.action=run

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
    controller(sim,relay,Pilot(**config.get("pilot",{})))
    c=Climb(**config['climb_support']);t2=relay.ref.t2
    if not 0.<c.begin<c.full<t2+c.end_relative or c.fade<=0.:raise ValueError('Invalid climb-support timing.')
    later=Return(**config['recovery'])
    steady=Return(engage=c.begin-t2,full=c.full-t2,end_s=t2+c.end_relative,hold=0.,fade=c.fade,
        reserve=c.reserve,wn=c.wn,knee=c.knee,up=c.up,trim_y=c.trim_y,steer_y=c.steer_y,
        center_z=c.center_z,boost=c.boost)
    guards=[Home(sim,relay,phase) for phase in (later,steady)]
    FootWrench(sim,relay,s)
    if config.get('preload'):LeanIn(sim,relay,config['preload'])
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
    pilot=Pilot(**config.get('pilot',{}))
    meta.update(palms_only=True,palm_capture=pilot.capture,pilot=asdict(pilot))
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
