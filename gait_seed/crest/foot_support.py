"""Match the planned foot wrench to the support available at the heel and toe.

Only the inverse-dynamics optimization is changed. The simulated G1,
terrain, solver parameters, servo model and integration are identical.
"""
from relay import *
from pathlib import Path
import argparse

@dataclass(frozen=True)
class Support:
    # Regularize the sign of the longitudinal center of pressure.
    moment_weight:float=.11
    deadband_m:float=.0003
    ramp_m:float=.001
    lever_m:float=.075
    # Limit newly loaded foot forces in the contact exchange.
    scale_N:float=390.
    bias_N:float=55.
    exponent:float=.5
    from_s:float=14.80
    to_s:float=30.50
    regularize_to_s:float=30.50
    ankle_release_s:float=0.
    ankle_fade_end_s:float=20.5
    steady_ankle_frequency:float=36.
    steady_ankle_margin:float=.055
    post_guard_depth_m:float=0.

class FootWrench:
    def __init__(self,sim,exchange,settings):
        self.sim=sim
        self.opt=settings
        self.feet=[sim.m.geom(side+'_foot').id for side in ('left','right')]
        self.original=sim.action
        self.exchange=exchange
        if settings.post_guard_depth_m:
            from relay_pressure import PredictPad
            self.upper=PredictPad(sim,replace(exchange.cfg,pad_depth=settings.post_guard_depth_m))
        self.install(sim.ctl)
        self.install(exchange.ctl)
        if settings.ankle_release_s:self.settle(exchange.ctl)
        sim.action=self.step

    def settle(self,control):
        # Reserve extra dorsiflexion margin during the forward lean.
        # Once the chest is supporting load, release the extra margin.
        action=control.action
        c=self.opt
        def phase(d,t):
            if t>c.ankle_release_s:
                w=blend((t-c.ankle_release_s)/(c.ankle_fade_end_s-c.ankle_release_s))
                control.k.ankle_guard=weighted(control.k.ankle_guard,c.steady_ankle_frequency,w)
                control.k.ankle_margin=weighted(control.k.ankle_margin,c.steady_ankle_margin,w)
            return action(d,t)
        control.action=phase

    def signed_gap(self,i,edge):
        d=self.sim.d;surf=self.sim.surface
        foot=self.feet[i]
        p=d.geom_xpos[foot]
        R=d.geom_xmat[foot].reshape(3,3)
        pt=p+edge*R[:,0]-.008*R[:,2]
        o,B=surf.frame(surf.project(pt))
        return float((pt-o)@B[:,2])

    def install(self,control):
        sample=control.ref.sample
        add_equalities=control.eq
        def track(t):
            vals,v,a=sample(t)
            self.share=vals[6]
            return vals,v,a

        def with_support(A,b):
            # Insert rows once, when this controller assembles the floating
            # base equations. Its two foot wrench blocks are at 35 and 41.
            if self.time<self.opt.regularize_to_s and len(A)==6 and np.any(A[:,:6]):
                assert A.shape[1] in (55,58)
                self.calls+=1
                for i in range(2):self.add(control,A.shape[1],i)
            return add_equalities(A,b)
        control.ref.sample=track
        control.eq=with_support

    def add(self,control,n,i):
        c=self.opt
        w=self.share[i]
        vertical=37+6*i
        if c.scale_N>0. and c.from_s<=self.time<c.to_s and 1.e-6<w<1.:
            row=np.zeros((1,n));row[0,vertical]=1.
            limit=c.bias_N+c.scale_N*w**c.exponent
            self.caps[i]=limit
            control.le(row,np.array([limit]))
        if not c.moment_weight:return
        a=self.signed_gap(i,-.09);b=self.signed_gap(i,.09)
        self.gaps[i]=a,b
        if min(a,b)>.001:return
        diff=a-b
        factor=(abs(diff)-c.deadband_m)/c.ramp_m
        if factor<=0.:return
        # The sole-site moment about y is approximately -x times the
        # contact normal. Shift its target to the lower end of the foot.
        lever=math.copysign(c.lever_m,diff)
        row=np.zeros((1,n));row[0,vertical+2]=1.;row[0,vertical]=lever
        weight=c.moment_weight*min(1.,factor)
        control.cost(row,np.zeros(1),weight)
        self.costs[i]=lever,weight

    def step(self,t):
        self.time=t
        self.gaps=np.zeros((2,2))
        self.caps=np.zeros(2);self.calls=0
        self.costs=np.zeros((2,2))
        target=self.original(t)
        assert self.calls==int(t<self.opt.regularize_to_s)
        c=self.opt;sim=self.sim
        if c.post_guard_depth_m:
            ref=self.exchange.ref
            if ref.u(t)>=ref.t3+.50:
                s=sim.surface
                ang=sim.scene.slope+math.degrees(s.angle(s.project(sim.d.qpos[36:39])))
                if ang>=5.:
                    fixed=self.upper.apply(sim.d.qpos[7:36],t,target)
                    sim.ctl.log['pad_delta']=fixed-target
                    target=fixed
        self.sim.ctl.log.update(sole_cap_N=self.caps,heel_toe_gap_m=self.gaps,moment_cost=self.costs)
        return target

def keep_palms(sim,exchange,settings):
    """Remove the torso exchange while keeping leg settings and guard windows."""
    action=exchange.original
    cfg=exchange.cfg
    ref=exchange.ref
    c=settings
    def hands(d,t):
        if not ref.window(t):return action(d,t)
        old=sim.k.ankle_guard,sim.k.ankle_margin
        w=0.
        if c.ankle_release_s and t>c.ankle_release_s:
            w=blend((t-c.ankle_release_s)/(c.ankle_fade_end_s-c.ankle_release_s))
        sim.k.ankle_guard=weighted(cfg.ankle_wn,c.steady_ankle_frequency,w)
        sim.k.ankle_margin=weighted(cfg.ankle_min,c.steady_ankle_margin,w)
        try:
            z=action(d,t)
            if cfg.pad_guard and ref.t2-.5<ref.u(t)<ref.t3+.2:
                fixed=exchange.pad.apply(d.qpos[7:36],t,z)
                sim.ctl.log['pad_delta']=fixed-z
                z=fixed
            return z
        finally:sim.k.ankle_guard,sim.k.ankle_margin=old
    sim.ctl.action=hands

def simulate(name,cfg,settings,end=None,verbose=0,palms_only=False):
    if (OUT/(name+'.npz')).exists() or (OUT/(name+'.json')).exists():raise FileExistsError(name)
    sim,p,f,r,relay,stop,xml=construct(cfg)
    if palms_only:keep_palms(sim,relay,settings)
    FootWrench(sim,relay,settings)
    a,reason,bad=integrate(sim,end,verbose=verbose)
    values=stats(sim,a)
    pair=a['sole_metrics'][:,:,0].sum(axis=1)
    m=a['sole_cap_N']>0.
    planned=a['sol'][:,[37,43]]
    values.update(force_peak_N=float(pair.max()),peak_time_s=float(a['t'][pair.argmax()]),
        above_700=int((pair>700.).sum()),max_cap_error_N=float((planned[m]-a['sole_cap_N'][m]).max(initial=0.)))
    info=report(p,sim,a)
    meta=dict(crossing=asdict(p),scene=asdict(sim.scene),hill=asdict(sim.surface.g),gravity=sim.world_gravity.tolist(),
        relay=asdict(cfg),support=asdict(settings),score=values,events=bad,reason=reason,finish=asdict(f),recovery=asdict(r),
        choice=stop.est.choice if stop else None,version=mj.__version__,gait=[asdict(g) for g in [sim.ref.a,sim.ref.b,sim.ref.c]],
        gains=[asdict(k) for k in [sim.k0,sim.k1,sim.k2]],results=info,qhash=hashlib.sha256(a['qpos'].tobytes()).hexdigest())
    if palms_only:meta['palms_only']=True
    print(name,reason,values,bad,flush=True)
    np.savez_compressed(OUT/(name+'.npz'),**a,meta=json.dumps(meta))
    (OUT/(name+'_scene.xml')).write_text(xml,encoding='utf8')
    (OUT/(name+'.json')).write_text(json.dumps(meta,indent=2),encoding='utf8')
    return values

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('name');ap.add_argument('--config',type=Path,required=True)
    ap.add_argument('--end',type=float);ap.add_argument('--verbose',type=int,default=0)
    ap.add_argument('--trace-only',action='store_true')
    ap.add_argument('--palms-only',action='store_true',help='Matched hands-only control, with the same physical chest pad.')
    args=ap.parse_args()
    config=json.loads(args.config.read_text(encoding='utf8'))
    OUT.mkdir(exist_ok=True)
    simulate(args.name,Relay(**config['relay']),Support(**config['support']),args.end,args.verbose,args.palms_only)
    if not args.trace_only and args.end is None:
        from relay_full import validate
        from relay_impact import evaluate
        validate(args.name)
        evaluate(args.name)
