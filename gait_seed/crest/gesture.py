"""Withdraw the hands, stand taller and relax the arms after a crest crossing.

All changes are target or weight schedules in the same dynamic WBC. The
transition uses a single measured arm pose at the onset of the arm descent.
No translational stabilization, additional contact, or state blending is used.
"""
from finish import *

@dataclass(frozen=True)
class Recovery:
    delay:float=.65
    duration:float=1.9
    blend:float=.65
    body_delay:float=.5
    x:float=.040
    rise:float=.05
    pitch:float=-.055
    waist:float=.030
    shoulder:float=.12
    roll:float=.22
    elbow:float=1.15
    arm_gain:float=.3
    torso_yaw:float=.75
    posture:float=.04
    wrist_pitch:float=.015
    null_rate:float=5.

def poses():
    p=Recovery()
    return [p,replace(p,x=.03,rise=.028),replace(p,x=.025,rise=.053),
            replace(p,x=.050,rise=.060,pitch=-.07),replace(p,x=.045,rise=.045,shoulder=.085,elbow=.92),
            replace(p,x=.03,rise=.040,shoulder=.025,elbow=.96,duration=1.3,blend=.4),
            replace(p,x=.022,rise=.05,shoulder=.025,elbow=1.20,duration=1.15,blend=.35),
            replace(p,null_rate=9.),replace(p,null_rate=13.),replace(p,null_rate=16.),
            replace(p,null_rate=12.,rise=.06,shoulder=.015,elbow=1.0,roll=.24),
            replace(p,null_rate=12.,rise=.06,shoulder=.045,elbow=1.1,roll=.24,pitch=-.025,x=.026),
            replace(p,null_rate=12.,rise=.06,shoulder=.15,elbow=1.15,roll=.26,duration=1.3)]

class ReturnArms:
    def __init__(self,sim,land):
        self.sim=sim;self.land=land
        self.at=sim.ref.at;sim.ref.at=self.targets
        self.act=sim.default_control;sim.default_control=self.control
        self.p=None;self.arm=None
        self.keys=['arm_null','palm','palm_r','base_yaw','torso_yaw','posture']
        self.start=[getattr(sim.k2,k) for k in self.keys]
        self.optimal=None

    def change(self,p):
        self.p=p;self.arm=None
        self.when=self.land.brake+p.delay
        q=np.array([p.shoulder,p.roll,.12,p.elbow,-.02,p.wrist_pitch,0.])
        self.optimal=np.r_[q,q*np.array([1.,-1.,-1.,1.,-1.,1.,-1.])]
        self.end=[p.arm_gain,0.,0.,p.torso_yaw,p.torso_yaw,p.posture]

    def body(self,t):
        p=self.p
        return phase_blend(t-self.when-p.body_delay-.5*p.duration,p.duration)

    def targets(self,t):
        base,R,ball,feet,pads,rot,wf,wh=self.at(t)
        if self.p is not None and t>self.when:
            p=self.p;u=self.body(t)
            base[0]+=p.x*u;base[2]+=p.rise*u;R=R@ry(p.pitch*u)
        return base,R,ball,feet,pads,rot,wf,wh

    def control(self,d,t):
        if self.p is not None and t>=self.when:
            p=self.p;ctl=self.sim.ctl
            if self.arm is None:self.arm=d.qpos[22:36].copy()
            a=phase_blend(t-self.when-.5*p.blend,p.blend)
            h=phase_blend(t-self.when-.5*p.duration,p.duration)
            w=self.body(t)
            for key,start,end in zip(self.keys,self.start,self.end):setattr(self.sim.k,key,start+a*(end-start))
            self.sim.k.joint_wn=5.+(p.null_rate-5.)*phase_blend(t-self.when-.75*p.duration,p.duration*.55)
            ctl.qref[15:29]=self.arm+h*(self.optimal-self.arm)
            ctl.qref[14]+=w*(p.waist-ctl.qref[14])
        return self.act(d,t)

def use(p,finish):
    sim=prepare(p);land=Landing(sim);land.change(finish)
    return sim,land,ReturnArms(sim,land)

def partial(name,source,indices):
    saved=json.loads((OUT/(source+'.json')).read_text())
    p=Crossing(**saved['crossing']);f=Finish(**saved['finish'])
    sim,land,arms=use(p,f);m=sim.m
    t0=land.brake+.58;dt=sim.scene.dt
    ix=round(t0/dt)
    record=np.load(OUT/(source+'.npz'))
    q,v,u=record['qpos'][ix],record['qvel'][ix],record['ctrl'][ix-1]
    options=list(sim.upper_changes)
    ends=round(min(sim.ref.end,t0+5.5)/dt)
    with (OUT/(name+'.jsonl')).open('x',encoding='utf8') as stream:
        for i in indices:
            d=sim.d=mj.MjData(m);d.time=t0;d.qpos[:]=q;d.qvel[:]=v;d.ctrl[:]=u
            mj.mj_forward(m,d)
            sim.upper_changes=list(options)
            sim.k=replace(sim.k2);sim.ctl.k=sim.k
            spec=poses()[i];arms.change(spec)
            rows=[];Q=[]
            for j in range(ix,ends):
                t=j*dt
                mj.mj_forward(m,d)
                d.ctrl[:]=sim.action(t)
                mj.mj_forward(m,d)
                pad=np.zeros((2,9));sole=np.zeros((2,2))
                *_,bad=contact_metrics(m,d,pad,sim.labels,sim.sites,sole)
                margin=np.minimum(d.qpos[7:36]-m.jnt_range[1:30,0],m.jnt_range[1:30,1]-d.qpos[7:36])
                Q.append(d.qpos.copy())
                rows.append((t,*d.qpos[:3],np.linalg.norm(d.qvel[:3]),sole[:,0].min(),
                             pad.sum(),sum(x[1] for x in bad),margin.min(),d.qpos[[10,16]].min(),
                             np.max(abs(d.qvel[21:35]))))
                mj.mj_step(m,d)
                if abs(d.qpos[1])>.28 or sim.ref.local(d.qpos[:3])[2]<.47:break
            b=np.asarray(rows)
            r=dict(index=i,settings=asdict(spec),duration=float(t-t0),terminal_speed=float(b[-250:,4].max()),
                   individual_foot_min=float(b[:,5].min()),contact=float(b[:,6:8].max()),
                   margin=float(b[:,8].min()),knee=float(b[:,9].min()),swing_speed=float(b[:,10].max()),
                   end_worst_arm_error=float(abs(np.array(Q)[-1,22:36]-arms.optimal).max()),
                   end_joint=np.array(Q)[-1,7:36].tolist())
            stream.write(json.dumps(r)+'\n');stream.flush()
            np.savez_compressed(OUT/(name+f'_{i}.npz'),qpos=np.asarray(Q),metrics=b)
            print(i,*[round(r[k],4) for k in ('duration','terminal_speed','individual_foot_min','contact',
                      'margin','knee','swing_speed','end_worst_arm_error')],flush=True)

def fresh(name,p,finish,pose):
    if (OUT/(name+'.npz')).exists():raise FileExistsError(name)
    sim,land,arms=use(p,finish)
    arms.change(pose)
    data=sim.run()
    out=save(name,p,sim,data)
    out.update(finish=asdict(finish),recovery=asdict(pose))
    (OUT/(name+'.json')).write_text(json.dumps(out,indent=2),encoding='utf8')
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();options(p)
    p.add_argument('--source');p.add_argument('--indices',nargs='+',type=int)
    p.add_argument('--from-tag');p.add_argument('--finish',type=int,default=0)
    a=p.parse_args()
    indices=a.indices or [0]
    if a.source:partial(a.tag,a.source,indices)
    else:
        if a.from_tag:
            m=json.loads((OUT/(a.from_tag+'.json')).read_text())
            spec=Crossing(**m['crossing']);f=Finish(**m['finish'])
        else:
            spec=Crossing(**{k:getattr(a,k) for k in vars(Crossing())})
            f=variants('elbow')[a.finish]
        fresh(a.tag,spec,f,poses()[indices[0]])
