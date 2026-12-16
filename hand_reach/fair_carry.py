"""Retain a stricter effective limit on a physically stronger arm.

A controller that works with 7 Nm should remain available at, for example,
10 Nm. Changing a physical MuJoCo range early would invalidate the paired
experiment. Instead use a command-side cap only at and after the declared
event whenever the hardware is stronger. Original and clipped position
servo requests are logged separately. This does not erase saturation.
"""
from dataclasses import dataclass,replace,asdict
import argparse
import numpy as np
import fair_push as F
from fair_hold import Stop,DAMP_GRID

@dataclass(frozen=True)
class Ceiling(Stop):
    virtual_Nm:float=7.
    def planning_limit(self,elapsed,lead,cap):
        return super().planning_limit(elapsed,lead,min(cap,self.virtual_Nm))
    def prepare(self,local,mode,cap,lead_ms):
        limit=min(cap,self.virtual_Nm)
        base=super().prepare(local,mode,limit,lead_ms)
        raw=local.action
        n=round((F.DURATION-F.GATE)/F.DT)
        idx=F.C.IDX;kp=local.ctl.Kp[idx]
        bound=np.full(n,25.);hits=np.zeros(n,dtype=bool)
        def action(d,t):
            u=raw(d,t);j=round((t-F.GATE)/F.DT)
            if limit<cap and j>=lead_ms//2:
                q=d.qpos[7+idx]
                desired=(u[idx]-q)*kp
                bound[j]=limit
                sat=abs(desired)>limit
                if np.any(sat):
                    hits[j]=bool((abs(desired)-limit).max()>1.e-7)
                    u=u.copy()
                    u[idx[sat]]=q[sat]+np.sign(desired[sat])*limit/kp[sat]
            return u
        local.action=action
        def finish(done):
            before,payload=base(done)
            after=hits[lead_ms//2:done]
            before.update(software_after_steps=int(after.sum()),effective_limit_Nm=limit,
                software_after_pct=float(100.*after.mean()) if len(after) else 0.)
            payload.update(command_cap=bound[:done],post_clipped=hits[:done])
            return before,payload
        return finish

@dataclass(frozen=True)
class Retain(Ceiling):
    """Retain both a low virtual ceiling and a stop-only planning box."""
    hold_box_Nm:float=12.22
    def planning_limit(self,elapsed,lead,cap):
        base=super().planning_limit(elapsed,lead,cap)
        weight=F.blend((elapsed+F.GATE-self.begin)/self.length)
        return base+weight*(self.hold_box_Nm-base)

def current():
    tuned=DAMP_GRID['gentle_hi']
    late=replace(tuned,prep_s=.76,smooth_s=.76)
    slow=replace(tuned,prep_s=10.,smooth_s=4.324)
    target=Ceiling(**asdict(late))
    early=Ceiling(**asdict(tuned))
    return dict(late_hold=late,slow_hold=slow,carry7=target,early7=early,
        raised=F.Policy(lift_mm=20),raised_budget=F.Policy(lift_mm=20,voluntary=15.04),
        raised_hold=replace(late,lift_mm=20),
        mild15=replace(target,voluntary=15.04),mild18=replace(target,voluntary=17.86),
        mild21=replace(target,voluntary=20.68),near12=replace(target,voluntary=12.22))

def run(caps,leads,tags,skip):
    w=F.World();menu=current()
    for cap in caps:
        for lead in leads:
            for tag in tags:
                result=w.run(tag,menu[tag],lead,cap,F.MODES,skip)
                for name,b in result['branches'].items():
                    a=b.get('anticipation',{})
                    print(name,'voluntary after',a.get('software_after_pct',0.),
                        'physical after',b['post_event_clip_pct'],'percent',flush=True)
                    if isinstance(menu[tag],Ceiling) and cap>menu[tag].virtual_Nm:
                        assert b['post_event_clip_steps']==0

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--caps',nargs='+',type=int,default=[7])
    ap.add_argument('--leads',nargs='+',type=int,default=[4324])
    ap.add_argument('--policies',nargs='+',choices=list(current()),default=['late_hold'])
    ap.add_argument('--skip-existing',action='store_true')
    a=ap.parse_args();run(a.caps,a.leads,a.policies,a.skip_existing)
