"""Use a short-lived high-grade support phase before the ordinary handover.

Only the QP references are changed. The two Home instances act as nested
wrappers on the same inverse dynamics controller. A later ankle guard takes
precedence over the guard used during the loaded, steady climb. Time is the
gait's elapsed travel clock in seconds. Nothing acts directly on the model.
"""
from payload_run import *

@dataclass(frozen=True)
class Climb:
    begin:float=20.96
    full:float=22.96
    end_relative:float=-.55
    fade:float=.6
    reserve:float=.062
    wn:float=38.
    knee:float=.171
    up:float=-.019
    trim_y:float=.65
    steer_y:float=0.
    center_z:float=0.
    boost:float=0.

def setup(config):
    cfg=Relay(**config['relay']);s=Support(**config['support'])
    if not config.get('informed') or config.get('swing') or config.get('initial'):raise ValueError('Expected a known-mass relay.')
    mass=config.get('mass',30.)
    delay=config.get('stop_delay_cycles',0)
    sim,p,f,r,relay,stop,xml=scene(cfg,mass,delay,True,config.get('top','arc'),config.get('facets',192),config.get('offsets'))
    assert abs(sim.m.body('boulder').mass[0]-mass)<1.e-9
    inertia=sim.m.body('boulder').inertia
    assert np.max(abs(inertia-mass*sim.scene.R**2*sim.scene.kappa))<1.e-7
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
