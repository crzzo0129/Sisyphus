"""Select when to let go from 50 Hz center observations on the deck.

The estimator sees forward displacement and forward velocity only. No contact
flag, hand force, friction parameter or object mass is passed to it. The
uphill whole-body controller continues to use its original 30 kg design.
"""
from crest_stress import *
from collections import deque

@dataclass(frozen=True)
class Target:
    station:float=1.93
    tolerance:float=.10
    first:int=87
    limit:int=94
    observe_cycle:int=85
    phase_advance:float=.10
    percentile:float=50.
    sampling:float=.020
    warmup:float=.10
    floor_velocity:float=.045
    min_samples:int=15
    gain_floor:float=.04
    mean_cycles:int=3
    fixed:int=0
    position_only:int=1
    touchdown:int=-1
    detach_mode:int=0

class StopEstimator:
    """One-dimensional causal estimator with one final phase decision."""
    def __init__(self,target,start=.50,period=.76):
        self.target=target
        self.period=period
        self.start=start
        self.when=start+target.observe_cycle*period-target.phase_advance
        self.history=[]
        self.decay=[]
        self.left=None
        self.choice=None
        if min(target.station,target.sampling,target.tolerance)<=0.:raise ValueError('Invalid target geometry.')
        if not target.observe_cycle+1<=target.first<=target.limit:raise ValueError('Decision too late.')
    def observe(self,t,x,v=None):
        r=self.target
        if self.choice is not None:return None
        if r.position_only:
            v=(x-self.history[-1][1])/(t-self.history[-1][0]) if self.history else 0.
        self.history.append([float(t),float(x),float(v)])
        if x>r.warmup and v>r.floor_velocity:
            if self.left is not None:
                t0,v0=self.left
                rate=math.log(v0/v)/(t-t0)
                if rate>0.:self.decay.append(rate)
            self.left=(t,v)
        else:self.left=None
        if t<self.when-1.e-7:return None
        values=np.asarray(self.history)
        events=self.when-self.period*np.arange(r.mean_cycles,-1,-1)
        X=np.interp(events,values[:,0],values[:,1])
        V=np.interp(events,values[:,0],values[:,2])
        dx=float(np.median(np.diff(X)))
        speed=float(np.median(V[1:]))
        beta=float(np.percentile(self.decay,r.percentile)) if len(self.decay)>=r.min_samples else None
        ok=bool(beta is not None and beta>r.gain_floor and dx>.035 and speed>r.floor_velocity)
        horizon=station=cycles=arrival=None
        if ok:
            horizon=float(speed/beta)
            station=float(x+horizon)
            cycles=r.observe_cycle+(r.station-station)/dx
            selected=int(np.clip(round(cycles),r.first,r.limit))
        else:selected=r.first
        if r.fixed:selected=r.fixed
        if ok:arrival=station+(selected-r.observe_cycle)*dx
        self.choice=dict(time_s=float(t),position_m=float(x),speed_m_s=float(v),
             observations=len(self.history),positive_rates=len(self.decay),estimated_rate_s_inv=beta,
             phase_displacements_m=X.tolist(),phase_velocities_m_s=V.tolist(),advance_per_cycle_m=dx,
             typical_velocity_m_s=speed,coast_prediction_m=horizon,immediate_endpoint_m=station,
             unconstrained_count=cycles,final_cycles=selected,predicted_endpoint_m=arrival,
             estimate_available=ok,clipped=bool(ok and not r.first<=round(cycles)<=r.limit))
        return selected

class Release:
    """Update only the scheduled end of gait, withdrawal and arm recovery."""
    def __init__(self,sim,land,arms,target):
        self.sim=sim;self.land=land;self.arms=arms
        self.p=target
        g=sim.ref.a
        period=2.*g.step_t
        self.est=StopEstimator(target,g.start,period)
        self.step=round(target.sampling/sim.scene.dt)
        if abs(self.step*sim.scene.dt-target.sampling)>1.e-9:raise ValueError('Sample rate must divide physics.')
        self.old=sim.action;sim.action=self.control
    def control(self,t):
        sim=self.sim;r=sim.ref
        if self.est.choice is None and round(t/sim.scene.dt)%self.step==0:
            x=(sim.d.qpos[36:39]-sim.surface.last)@sim.surface.tangent
            v=None if self.p.position_only else sim.d.qvel[35:38]@sim.surface.tangent
            new=self.est.observe(t,x,v)
            if new is not None:
                if t>=self.est.start+new*self.est.period-max(.35,self.land.opt.lead):
                    raise ValueError('Late decision.')
                if not self.p.first<=new<=self.p.limit:raise ValueError('Invalid gait count.')
                r.duration=new*self.est.period
                for g in (r.a,r.b,r.c,r.g):g.stop_cycle=new
                r.plan=replace(r.plan,cycles=new)
                sim.plan=r.plan
                self.land.brake=self.est.start+r.duration
                self.arms.change(self.arms.p)
        return self.old(t)

def new_controller(p,finish,pose,changes,target,cap=None):
    # Keep one episode length independent of the selected stop timing.
    sim,initial=reset_controller(p,finish,pose,changes)
    # Reference.at and the WBC are scheduled using the full horizon until
    # the decision. Changes before the time of the decision are impossible.
    sim.ref.duration=target.limit*(2.*sim.ref.a.step_t)
    sim.ref.end=sim.ref.duration+sim.ref.a.start+sim.ref.a.ramp+p.hold
    land=sim.ctl.action.__self__
    arms=sim.default_control.__self__
    land.brake=sim.ref.a.start+sim.ref.duration
    arms.change(pose)
    if cap is not None:
        from adaptive_reach import AdaptiveReach
        guard=AdaptiveReach(sim,land,target.detach_mode);guard.opt=cap
    if target.touchdown>=0:
        from touchdown import Touchdown,candidates_touch
        landing_guard=Touchdown(sim,candidates_touch()[target.touchdown])
    stop=Release(sim,land,arms,target)
    return sim,initial,stop

def fresh_adaptive(name,recipe,changes,target,cap=None):
    if (OUT/(name+'.npz')).exists():raise FileExistsError(name)
    p,f,pose=preset(recipe)
    sim,initial,stop=new_controller(p,f,pose,changes,target,cap)
    trace=sim.run()
    out=save(name,p,sim,trace)
    stats=score(name,sim,trace,out['results'])
    error=float(stats['final_ball_progress_on_deck_m']-target.station)
    report=dict(recipe=recipe,changed=changes,score=stats,choice=stop.est.choice,
        target=asdict(target),reach=asdict(cap) if cap is not None else None,
        endpoint_error_mm=1000.*error,
        within_zone=bool(stats['finished_and_still'] and abs(error)<=target.tolerance),
        with_contact_screen=bool(stats['continuous_screen'] and abs(error)<=target.tolerance))
    out.update(finish=asdict(f),recovery=asdict(pose),nominal_controller=initial,
               changed_physics=changes,adaptive=report,score=stats)
    (OUT/(name+'.json')).write_text(json.dumps(out,indent=2),encoding='utf8')
    np.savez_compressed(OUT/(name+'_observed.npz'),t_x_v=np.array(stop.est.history),
                        log_decay_samples=np.asarray(stop.est.decay))
    print(name,report['within_zone'],report['with_contact_screen'],round(error*1000,1),stop.est.choice,flush=True)
    return report

def offline(name,r):
    meta=json.loads((OUT/(name+'.json')).read_text(encoding='utf8'))
    x=np.load(OUT/(name+'.npz'));s=Summit(Hill(**meta['hill']))
    est=StopEstimator(r);t=x['t'];dt=meta['scene']['dt']
    X=(x['qpos'][:,36:39]-s.last)@s.tangent;V=x['qvel'][:,35:38]@s.tangent
    for i in range(0,len(t),round(r.sampling/dt)):
        est.observe(t[i],X[i],V[i])
        if est.choice is not None:break
    return est.choice

def experiments():
    return [{}]+tests('load')+[dict(mass=m,rolling=r) for m in (29.,31.) for r in (.013,.017)]

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('--recipe',choices=('17b','18e'),default='17b')
    p.add_argument('--indices',type=int,nargs='+',default=[0])
    p.add_argument('--offline',action='store_true');p.add_argument('--reach',type=int)
    for k,v in vars(Target()).items():p.add_argument('--'+k,type=type(v),default=v)
    a=p.parse_args();target=Target(**{k:getattr(a,k) for k in vars(Target())})
    if a.offline:print(offline(a.tag,target))
    else:
        cap=None
        if a.reach is not None:
            from deck_feedback import proposals
            cap=proposals()[a.reach]
        OUT.mkdir(exist_ok=True)
        with (OUT/(a.tag+'.jsonl')).open('x',encoding='utf8') as stream:
            for i in a.indices:
                tag=a.tag+f'_{i:02d}'
                r=fresh_adaptive(tag,a.recipe,experiments()[i],target,cap)
                stream.write(json.dumps(r)+'\n');stream.flush()
