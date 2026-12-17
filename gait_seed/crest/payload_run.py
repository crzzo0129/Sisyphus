"""Replay a known-mass, 29-actuator relay and run the standard independent validation."""
from payload_control import *

def informed_controller(p,finish,pose,target,cap,offsets=None):
    from gesture import use
    from adaptive_reach import AdaptiveReach
    from touchdown import Touchdown,candidates_touch
    if offsets is not None:
        from gesture import ReturnArms
        from finish import Landing
        from drive import prepare
        sim=prepare(p,adjust=adjust_design(Load(**offsets)))
        land=Landing(sim);land.change(finish);arms=ReturnArms(sim,land)
    else:sim,land,arms=use(p,finish)
    arms.change(pose)
    assert sim.ctl.cfg.mass==p.mass==sim.scene.mass
    assert np.all(sim.d.qvel==0.)
    sim.ref.duration=target.limit*(2.*sim.ref.a.step_t)
    sim.ref.end=sim.ref.duration+sim.ref.a.start+sim.ref.a.ramp+p.hold
    land.brake=sim.ref.a.start+sim.ref.duration
    arms.change(pose)
    if cap is not None:
        guard=AdaptiveReach(sim,land,target.detach_mode);guard.opt=cap
    if target.touchdown>=0:
        landing_guard=Touchdown(sim,candidates_touch()[target.touchdown])
    stop=Release(sim,land,arms,target)
    return sim,stop

def scene(cfg,weight=30.,delay=0,informed=False,top='arc',facets=192,offsets=None):
    # Published load-transfer cases use the known mass flag.
    if weight==30. and delay==0 and not informed and top=='arc' and facets==192:return construct(cfg)
    p,f,r=preset('17b')
    p=replace(p,angle=cfg.angle,apex=cfg.peak,climb_speed=cfg.climb,low_speed=cfg.speed,top=top,facets=facets)
    opt,script=basis(cfg)
    if not cfg.guarded:raise ValueError('Needs the same terminal controller.')
    target,cap=recipe(cfg.fixed)
    target=replace(target,detach_mode=cfg.detachment,observe_cycle=target.observe_cycle+delay,
                   first=target.first+delay,limit=target.limit+delay)
    if informed:
        p=replace(p,mass=weight)
        sim,stop=informed_controller(p,f,r,target,cap,offsets)
    else:
        sim,initial,stop=new_controller(p,f,r,{'mass':weight},target,cap)
        assert sim.ctl.cfg.mass==30.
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

def lateral_capture(sim,relay):
    """Give the palm controller the exchange's lateral landing correction."""
    ref=relay.ref;c=relay.cfg
    original=sim.ctl.ref.sample
    error=0.
    def sample(t):
        nonlocal error
        vals,v,a=original(t)
        if ref.window(t):
            raw=sim.est.qpos[1]-vals[0][1]+c.capture_v*(sim.est.qvel[1]-v[0][1])
            error+=(raw-error)*min(1.,sim.scene.dt/max(1.e-6,c.capture_time))
            u=ref.u(t)
            amp=blend((u-ref.t0+.2)/.7)*blend((ref.t3+.45-u)/.7)
            vals[3][:,1]+=np.clip(c.capture*error,-.06,.06)*amp
        return vals,v,a
    sim.ctl.ref.sample=sample

def trial(name,config,verbose=0,until=None,hands=False,capture=False):
    if (OUT/(name+'.npz')).exists() or (OUT/(name+'.json')).exists():raise FileExistsError(name)
    if not config.get('informed') or config.get('swing'):raise ValueError('Expected a known-mass relay recipe.')
    cfg=Relay(**config['relay']);settings=Support(**config['support'])
    mass=config.get('mass',30.)
    delay=config.get('stop_delay_cycles',0)
    sim,p,f,r,relay,stop,xml=scene(cfg,mass,delay,config.get('informed',False),config.get('top','arc'),config.get('facets',192),config.get('offsets'))
    assert abs(sim.m.body('boulder').mass[0]-mass)<1.e-9
    inertia=sim.m.body('boulder').inertia
    assert np.max(abs(inertia-mass*sim.scene.R**2*sim.scene.kappa))<1.e-7
    if capture and not hands:raise ValueError('Lateral compensation is built into the chest exchange.')
    if hands:keep_palms(sim,relay,settings)
    if capture:lateral_capture(sim,relay)
    if config.get('recovery'):
        Home(sim,relay,Return(**config['recovery']))
    FootWrench(sim,relay,settings)
    if config.get('preload'):
        LeanIn(sim,relay,config['preload'])
    if config.get('initial'):
        Approach(sim,relay,Lead(**config['initial']))
    a,reason,bad=integrate(sim,until,verbose=verbose)
    values=stats(sim,a);pair=a['sole_metrics'][:,:,0].sum(axis=1)
    mask=a['sole_cap_N']>0.;planned=a['sol'][:,[37,43]]
    values.update(force_peak_N=float(pair.max()),peak_time_s=float(a['t'][pair.argmax()]),
        above_700=int(np.sum(pair>700.)),max_cap_error_N=float((planned[mask]-a['sole_cap_N'][mask]).max(initial=0.)))
    info=report(p,sim,a)
    meta=dict(crossing=asdict(p),nominal_mass=sim.nominal.mass,stop_delay_cycles=delay,scene=asdict(sim.scene),hill=asdict(sim.surface.g),gravity=sim.world_gravity.tolist(),
        relay=asdict(cfg),support=asdict(settings),score=values,events=bad,reason=reason,finish=asdict(f),recovery=asdict(r),
        choice=stop.est.choice if stop else None,version=mj.__version__,gait=[asdict(g) for g in [sim.ref.a,sim.ref.b,sim.ref.c]],
        gains=[asdict(k) for k in [sim.k0,sim.k1,sim.k2]],results=info,qhash=hashlib.sha256(a['qpos'].tobytes()).hexdigest())
    if hands:meta['palms_only']=True
    if capture:meta['palm_capture']=True
    if config.get('initial'):meta['initial']=config['initial']
    if config.get('preload'):meta['preload']=config['preload']
    if config.get('recovery'):meta['late_balance']=config['recovery']
    if config.get('offsets') is not None:meta['offsets']=config['offsets']
    print(name,reason,values,bad,flush=True)
    np.savez_compressed(OUT/(name+'.npz'),**a,meta=json.dumps(meta))
    (OUT/(name+'_scene.xml')).write_text(xml,encoding='utf8')
    (OUT/(name+'.json')).write_text(json.dumps(meta,indent=2),encoding='utf8')
    return values

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('--config',type=Path,required=True)
    p.add_argument('--verbose',type=int,default=0);p.add_argument('--end',type=float)
    p.add_argument('--trace-only',action='store_true');p.add_argument('--palms-only',action='store_true')
    p.add_argument('--palm-capture',action='store_true',help='Lateral landing feedback during the nominal exchange window.')
    a=p.parse_args();OUT.mkdir(exist_ok=True)
    trial(a.tag,json.loads(a.config.read_text(encoding='utf8')),a.verbose,a.end,a.palms_only,a.palm_capture)
    if not a.trace_only and a.end is None:
        from relay_full import validate
        from relay_impact import evaluate
        validate(a.tag)
        evaluate(a.tag)
