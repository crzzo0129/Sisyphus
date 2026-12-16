"""Reproduce the 30 kg, 12 to 18 degree chest exchange over a convex crest."""
from foot_support import OUT,Support,Relay,FootWrench,keep_palms,construct,preset,basis,recipe
from relay import new_controller,assembly,compare_body,labels,RelayControl,integrate,stats,report,mj
from dataclasses import replace,asdict
from pathlib import Path
import numpy as np
import json,argparse,hashlib

def prepare(config):
    cfg=Relay(**config['relay'])
    support=Support(**config['support'])
    assert cfg.angle==18. and cfg.guarded and cfg.headless
    delay=config.get('stop_delay_cycles',0)
    top=config.get('top','arc')
    facets=config.get('facets',192)
    assert top in ('arc','circlemesh') and isinstance(delay,int) and delay>=0
    if top=='arc' and delay==0:
        sim,p,f,r,relay,stop,xml=construct(cfg)
    else:
        p,f,r=preset('17b')
        p=replace(p,angle=cfg.angle,apex=cfg.peak,climb_speed=cfg.climb,low_speed=cfg.speed,top=top,facets=facets)
        opt,script=basis(cfg)
        target,cap=recipe(cfg.fixed)
        target=replace(target,detach_mode=cfg.detachment,observe_cycle=target.observe_cycle+delay,
                       first=target.first+delay,limit=target.limit+delay)
        sim,_,stop=new_controller(p,f,r,{},target,cap)
        xml=assembly(sim.surface,sim.scene,script,cfg.headless)
        m=mj.MjModel.from_xml_string(xml)
        compare_body(sim.m,m)
        d=mj.MjData(m)
        d.qpos[:]=sim.d.qpos;d.qvel[:]=sim.d.qvel;d.ctrl[:]=sim.d.ctrl
        sim.d=d;sim.m=m;mj.mj_forward(m,d)
        sim.labels=labels(m,sim.surface)
        sim.sites=[m.site(side+'_'+kind).id for kind in ('sole','palm') for side in ('left','right')]
        relay=RelayControl(sim,cfg,opt,script)
    assert sim.ctl.cfg.mass==sim.scene.mass==sim.m.body('boulder').mass[0]==30.
    assert np.max(abs(sim.m.body('boulder').inertia-30.*sim.scene.R**2*sim.scene.kappa))<1.e-7
    return cfg,support,sim,p,f,r,relay,stop,xml

def trial(name,config,verbose=0,hands=False):
    if (OUT/(name+'.npz')).exists() or (OUT/(name+'.json')).exists():raise FileExistsError(name)
    cfg,settings,sim,p,f,r,relay,stop,xml=prepare(config)
    if hands:keep_palms(sim,relay,settings)
    FootWrench(sim,relay,settings)
    a,reason,bad=integrate(sim,verbose=verbose)
    values=stats(sim,a);pair=a['sole_metrics'][:,:,0].sum(axis=1)
    mask=a['sole_cap_N']>0.;planned=a['sol'][:,[37,43]]
    values.update(force_peak_N=float(pair.max()),peak_time_s=float(a['t'][pair.argmax()]),
        above_700=int(np.sum(pair>700.)),max_cap_error_N=float((planned[mask]-a['sole_cap_N'][mask]).max(initial=0.)))
    info=report(p,sim,a)
    meta=dict(crossing=asdict(p),nominal_mass=sim.nominal.mass,stop_delay_cycles=config.get('stop_delay_cycles',0),
        scene=asdict(sim.scene),hill=asdict(sim.surface.g),gravity=sim.world_gravity.tolist(),
        relay=asdict(cfg),support=asdict(settings),score=values,events=bad,reason=reason,finish=asdict(f),recovery=asdict(r),
        choice=stop.est.choice,version=mj.__version__,gait=[asdict(g) for g in [sim.ref.a,sim.ref.b,sim.ref.c]],
        gains=[asdict(k) for k in [sim.k0,sim.k1,sim.k2]],results=info,qhash=hashlib.sha256(a['qpos'].tobytes()).hexdigest())
    if hands:meta['palms_only']=True
    print(name,reason,values,bad,flush=True)
    np.savez_compressed(OUT/(name+'.npz'),**a,meta=json.dumps(meta))
    (OUT/(name+'_scene.xml')).write_text(xml,encoding='utf8')
    (OUT/(name+'.json')).write_text(json.dumps(meta,indent=2),encoding='utf8')
    return values

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('--config',type=Path,required=True)
    p.add_argument('--verbose',type=int,default=0)
    p.add_argument('--trace-only',action='store_true');p.add_argument('--palms-only',action='store_true')
    a=p.parse_args();OUT.mkdir(exist_ok=True)
    trial(a.tag,json.loads(a.config.read_text(encoding='utf8')),a.verbose,a.palms_only)
    if not a.trace_only:
        from relay_full import validate
        from relay_impact import evaluate
        validate(a.tag)
        evaluate(a.tag)
