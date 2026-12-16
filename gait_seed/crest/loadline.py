"""Heavier-boulder trials with the original contact geometry and actuators.

The optional shift compensates a *design* increase in expected hand moment.
It is not an online payload estimate. Only controller references and planning
weights differ. Actual dynamics always use the requested physical ball mass.
"""
from gesture import *

@dataclass(frozen=True)
class Load:
    lower:float=.70
    high:float=.64
    shorten:float=1.
    bend:float=0.
    narrower:float=0.
    pad_drop:float=.5
    support:float=36.
    lift:float=-1.
    arm:float=.98
    shoulder:float=0.
    yaw:float=-1.
    lead:float=.55
    derivative:float=0.

def settings():
    a=Load()
    return [replace(a,lower=0.,high=0.,arm=.94),a,
            replace(a,lower=.40,high=.38),replace(a,lower=1.,high=.85),
            replace(a,narrower=.012,support=42.,lift=.10),
            replace(a,lower=.6,high=.65,shorten=.75,bend=.8,narrower=.01,pad_drop=1.),
            replace(a,lower=.85,high=.74,shorten=.95,bend=.6,narrower=.012,support=42.,lift=.10),
            replace(a,lower=.50,high=.50,bend=1.5,narrower=.014,yaw=8.,lift=.10,support=40.),
            replace(a,lower=.60,high=.56,narrower=.018,support=40.,lift=.12,derivative=.10)]

def adjust_design(L):
    def apply(sim,p,g0,g1,k0,k1):
        M=sim.m.body_subtreemass[sim.m.body('pelvis').id]
        def ref(g,angle,a):
            u=math.radians(angle)
            load=((p.mass-30.)/M)*(math.sin(u)+sim.scene.rolling/sim.scene.R*math.cos(u))
            shift=a*load
            shape=math.sqrt(g.pz**2+g.px**2-(g.px+shift)**2)-g.pz
            return replace(g,px=g.px+shift,pz=g.pz+L.shorten*shape,ang=g.ang+L.bend*load,
                           hz=g.hz+L.pad_drop*shape,hy=g.hy-L.narrower,bx=g.bx+L.shoulder)
        g0=ref(g0,p.initial,L.lower);g1=ref(g1,p.angle,L.high)
        k0=replace(k0,support_N=L.support)
        k1=replace(k1,support_N=L.support,lateral_aim=L.lead,lateral_aim_d=L.derivative,
                   lift_ratio=L.lift if L.lift>=0. else k1.lift_ratio,
                   yaw_mix=L.yaw if L.yaw>=0. else k1.yaw_mix)
        if not 0.<L.arm<=1.:raise ValueError('Must stay within physical torque limits.')
        sim.ctl.tmin[15:]=sim.m.jnt_actfrcrange[16:30,0]*L.arm
        sim.ctl.tmax[15:]=sim.m.jnt_actfrcrange[16:30,1]*L.arm
        return g0,g1,k0,k1
    return apply

def run_trial(name,p,setting,finish,pose=None,duration=None,verbose=0):
    if (OUT/(name+'.npz')).exists():raise FileExistsError(name)
    sim=prepare(p,adjust=adjust_design(setting));land=Landing(sim);land.change(finish)
    if pose is not None:
        arm=ReturnArms(sim,land);arm.change(pose)
    data=sim.run(duration,verbose=verbose)
    out=save(name,p,sim,data)
    out.update(payload_design=asdict(setting),finish=asdict(finish),recovery=asdict(pose) if pose else None)
    (OUT/(name+'.json')).write_text(json.dumps(out,indent=2),encoding='utf8')
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();options(p);p.add_argument('--indices',type=int,nargs='+',default=[1])
    p.add_argument('--landing',type=int,default=0);p.add_argument('--pose',type=int)
    a=p.parse_args();trial=Crossing(**{k:getattr(a,k) for k in vars(Crossing())})
    with (OUT/(a.tag+'.jsonl')).open('x',encoding='utf8') as report_stream:
        for i in a.indices:
            trial_name=a.tag+f'_{i:02d}'
            out=run_trial(trial_name,trial,settings()[i],variants('elbow')[a.landing],
                          None if a.pose is None else poses()[a.pose],a.duration,a.verbose)
            report_stream.write(json.dumps(dict(name=trial_name,**out['results']))+'\n')
            report_stream.flush()
