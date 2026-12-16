"""Optional binary touch input and a noisy 50 Hz endpoint position.

Only the supervisor receives the synthetic noise. The inner WBC still uses
its simulator state. The binary flag says whether any palm tile carried load
during the last 20 ms. Keep one code path for predicting the complete state
and a separate, read-only copy for sensing; compare every latched bit against
the forces recorded on the actual forward pass after the trial.
"""
from adaptive_stop import *
from deck_feedback import proposals
from coast_noise import free_spans,fit_rates,recovered_cycles

class TouchRule:
    def __init__(self,target,start,period,sigma_mm,seed):
        self.target=target;self.start=start;self.period=period
        self.when=start+period*target.observe_cycle-target.phase_advance
        self.history=[];self.choice=None;self.latched=False
        self.sigma=sigma_mm*.001
        self.rng=np.random.default_rng(seed)
    def observe(self,t,x,v=None):
        r=self.target
        y=float(x+self.sigma*self.rng.standard_normal())
        self.history.append((float(t),y,int(self.latched)))
        self.latched=False
        if t<self.when-1.e-7:return None
        rows=np.asarray(self.history)
        tt,position,hit=rows.T
        free=(hit[1:]==0.)&(position[:-1]>r.warmup)
        spans=free_spans(free,round(.16/r.sampling))
        valid=bool(len(spans)>=2)
        beta=None;v_est=None;dx=None;prediction=None
        if valid:
            beta=float(fit_rates(position[None],r.sampling,spans)[0])
            choice=int(recovered_cycles(position[None],np.array([beta]),r)[0])
            k=round(self.period/r.sampling)
            dx=float(np.median(np.diff(position[-1-r.mean_cycles*k::k])))
            v_est=dx/self.period
            prediction=float(position[-1]+v_est/beta+(choice-r.observe_cycle)*dx)
        else:choice=r.first
        self.choice=dict(time_s=float(t),position_m=y,observations=len(rows),
             estimated_rate_s_inv=beta,final_cycles=choice,predicted_endpoint_m=prediction,
             advance_per_cycle_m=dx,typical_velocity_m_s=v_est,
             estimate_available=valid,span_count=len(spans),
             free_intervals_s=[[float(tt[i]),float(tt[j-1])] for i,j in spans])
        return choice

class Latch:
    def __init__(self,sim,rule):
        self.sim=sim;self.rule=rule;self.act=sim.action
        self.meter=mj.MjData(sim.m)
        self.pads={sim.m.geom(f'{side}_pad_{k}').id for side in ('left','right') for k in range(9)}
        self.ball=sim.m.geom('ball').id;self.cf=np.zeros(6)
        sim.action=self.action
    def action(self,t):
        u=self.act(t)
        if self.rule.choice is not None or self.rule.latched:return u
        sim=self.sim
        d=sim.d
        # Fast reject without reading any force or touching the physical state.
        if not any((c.geom1==self.ball and c.geom2 in self.pads) or
                   (c.geom2==self.ball and c.geom1 in self.pads) for c in d.contact):return u
        p=self.meter
        p.time=d.time;p.ctrl[:]=u;p.qpos[:]=d.qpos;p.qvel[:]=d.qvel
        p.qacc_warmstart[:]=d.qacc_warmstart
        mj.mj_forward(sim.m,p)
        total=0.
        for j,c in enumerate(p.contact):
            if ((c.geom1==self.ball and c.geom2 in self.pads) or
                (c.geom2==self.ball and c.geom1 in self.pads)):
                mj.mj_contactForce(sim.m,p,j,self.cf)
                total+=self.cf[0]
                if total>1.e-6:
                    self.rule.latched=True
                    break
        return u

def run(tag,index,sigma,seed,reference='17b'):
    if (OUT/(tag+'.npz')).exists():raise FileExistsError(tag)
    p,f,r=preset(reference)
    target=Target(touchdown=2,detach_mode=1)
    cap=proposals()[11]
    changes=experiments()[index]
    sim,nominal,stop=new_controller(p,f,r,changes,target,cap)
    rule=TouchRule(target,stop.est.start,stop.est.period,sigma,seed)
    stop.est=rule
    meter=Latch(sim,rule)
    trace=sim.run()
    out=save(tag,p,sim,trace)
    stats=score(tag,sim,trace,out['results'])
    rows=np.asarray(rule.history)
    stride=round(target.sampling/sim.scene.dt)
    hand=trace['pad_N'].sum(axis=(1,2))[:stride*(len(rows)-1)].reshape(-1,stride)
    contact=np.max(hand,axis=1)>1.e-6
    mismatch=int(np.sum(contact!=(rows[1:,2]>0.)))
    X=(trace['qpos'][::stride,36:39][:len(rows)]-sim.surface.last)@sim.surface.tangent
    actual_sigma=float(np.std(X-rows[:,1])*1.e3)
    report=dict(source=reference,physical_change=changes,nominal_controller=nominal,
                target=asdict(target),choice=rule.choice,seed=seed,sigma_mm=sigma,
                realized_noise_sd_mm=actual_sigma,palm_touch_bit_mismatch=mismatch,
                score=stats,endpoint_error_mm=1.e3*(stats['final_ball_progress_on_deck_m']-target.station))
    out.update(finish=asdict(f),recovery=asdict(r),nominal_controller=nominal,changed_physics=changes,
               touch_supervisor=report,score=stats)
    (OUT/(tag+'.json')).write_text(json.dumps(out,indent=2),encoding='utf8')
    np.savez_compressed(OUT/(tag+'_touch.npz'),t_x_touch=rows,true_x=X)
    print(tag,rule.choice,'noise',actual_sigma,'mismatches',mismatch,report['endpoint_error_mm'])
    if mismatch:raise RuntimeError('Touch history and physical simulation disagree.')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('--index',type=int,default=3)
    p.add_argument('--sigma',type=float,default=.25);p.add_argument('--seed',type=int,default=21041)
    p.add_argument('--reference',choices=('17b','18e'),default='17b')
    a=p.parse_args();OUT.mkdir(exist_ok=True)
    run(a.tag,a.index,a.sigma,a.seed,a.reference)
