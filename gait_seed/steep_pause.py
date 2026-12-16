"""Bring the rolling push to rest on the upper slope, then start again.

Only the reference clock and its lateral sway envelope are interrupted. Both
free bodies, the actuator states and the contact solver run continuously.
"""
import argparse,json
from dataclasses import dataclass,asdict,replace
import numpy as np
from steep import build,designs,OUT
from ramp import RampReference,clock,phase_blend

@dataclass(frozen=True)
class Pause:
    first_cycles:int=37
    hold_cycles:int=5
    final_cycles:int=14

class StopReference(RampReference):
    def __init__(self,plan,surface,cfg,g0,g1,pause):
        self.first=2.*g0.step_t*pause.first_cycles
        self.wait=2.*g0.step_t*pause.hold_cycles
        self.restart=self.first+self.wait
        super().__init__(plan,surface,cfg,g0,g1)
        if self.wait<g0.ramp+1.25 or self.restart>=self.duration:
            raise ValueError('Need a real stop and a second walking interval.')
    def travel(self,t):
        x=t-self.a.start
        h=self.a.ramp
        return clock(x,h)-clock(x-self.first,h)+clock(x-self.restart,h)-clock(x-self.duration,h)
    def at(self,t):
        base,R,ball,feet,palms,rot,wf,wh=super().at(t)
        u=t-self.a.start-.5*self.a.ramp+self.a.sway_phase
        gate=phase_blend(self.first-u+.37,.48)+phase_blend(u-self.restart+.37,.48)
        base[1]*=gate
        palms[:,1]+=ball[1]*(gate-1.)
        ball[1]*=gate
        return base,R,ball,feet,palms,rot,wf,wh

def make(case,pause):
    if case=='17':ext=designs('waist17')[1]
    elif case=='18':ext=designs('aim18')[1]
    else:
        from steep import Extension
        src=json.loads((OUT/(case+'.json')).read_text())
        ext=Extension(**src['extension'])
    p=replace(ext,cycles=pause.first_cycles+pause.hold_cycles+pause.final_cycles)
    sim=build(p)
    sim.ref=StopReference(sim.plan,sim.surface,sim.nominal,sim.ref.a,sim.ref.b,pause)
    sim.ctl.ref=sim.ref
    if sim.ref.station(sim.ref.first)<sim.surface.end:
        raise ValueError('Pause must occur on the upper plane.')
    return sim,p

def summarize(name):
    meta=json.loads((OUT/(name+'.json')).read_text())
    pa=Pause(**meta['pause'])
    g=meta['gait']
    sc=meta['scene']
    t0=g['start']+2.*pa.first_cycles*g['step_t']
    t1=t0+g['ramp']
    t2=t0+2.*pa.hold_cycles*g['step_t']
    t3=t2+g['ramp']
    t4=t2+2.*pa.final_cycles*g['step_t']
    periods={'approach_to_stop':(t0-1.52,t0),'braking':(t0,t1),'pause_target':(t1,t2),
             'settled_pause':(t1+1.,t2-.05),'restart':(t2,t3),
             'after_restart':(t3,t4),'final_hold':(t4+g['ramp']+.25,meta['results']['duration_s'])}
    s=np.load(OUT/(name+'.npz'))
    t=s['t'];q=s['qpos'];v=s['qvel'];f=s['sole_metrics'][:,:,0].sum(axis=1)
    load=s['pad_N'].sum(axis=2).max(axis=1)
    theta=np.deg2rad(meta['grade']['final_deg']-meta['grade']['initial_deg'])
    tangent=np.array([np.cos(theta),0.,np.sin(theta)])
    gravity=np.array(meta['gravity'])
    x=q[:,36:39]@tangent
    vx=v[:,35:38]@tangent
    mass=sc['mass'];inertia=mass*sc['kappa']*sc['R']**2
    kinetic=.5*mass*(v[:,35:38]**2).sum(axis=1)+.5*inertia*(v[:,38:41]**2).sum(axis=1)
    report=dict(case=name,upper_deg=meta['grade']['final_deg'],requested_stationary_s=t2-t1,periods={})
    for key,(a,b) in periods.items():
        ix=np.where((t>=a-1.e-9)&(t<b-1.e-9))[0]
        if not len(ix):continue
        i=ix[0];j=min(len(t)-1,ix[-1]+1)
        report['periods'][key]=dict(start_s=float(t[i]),end_s=float(t[j]),speed_mean_mps=float(vx[ix].mean()),
            speed_abs_max_mps=float(abs(vx[ix]).max()),progress_m=float(x[j]-x[i]),
            max_rollback_m=float((np.maximum.accumulate(x[ix])-x[ix]).max()),
            ke_start_J=float(kinetic[i]),ke_end_J=float(kinetic[j]),ke_max_J=float(kinetic[ix].max()),
            potential_gain_J=float(-mass*gravity@(q[j,36:39]-q[i,36:39])),
            min_hand_N=float(load[ix].min()),min_foot_N=float(f[ix].min()),max_foot_N=float(f[ix].max()),
            max_lateral_m=float(abs(q[ix,37]).max()),min_grade_deg=float(s['grade'][ix].min()))
    angle0=report['periods'].get('settled_pause',{})
    after=report['periods'].get('after_restart',{})
    r=meta['results']
    report['restart_demonstrated']=bool(angle0 and after and angle0['speed_abs_max_mps']<.01 and
       angle0['min_grade_deg']>=meta['grade']['final_deg']-1.e-4 and after['progress_m']>1. and
       r['max_extra_N']==0. and r['limit_margin_rad']>0. and r['end_speed']<.01 and
       r['unloaded_fraction']==0. and f.min()>=10. and t[-1]>t4+g['ramp']+1.)
    (OUT/(name+'_pause.json')).write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2))
    return report

def run(case,name,pause):
    sim,ext=make(case,pause)
    data=sim.run()
    meta=sim.save(name,data)
    meta['pause']=asdict(pause)
    meta['extension']=asdict(ext)
    meta['parent_case']=case
    (OUT/(name+'.json')).write_text(json.dumps(meta,indent=2),encoding='utf8')
    return summarize(name)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('case');p.add_argument('tag')
    p.add_argument('--first',type=int,default=37)
    p.add_argument('--pause',type=int,default=5)
    p.add_argument('--final',type=int,default=14)
    a=p.parse_args()
    run(a.case,a.tag,Pause(a.first,a.pause,a.final))
