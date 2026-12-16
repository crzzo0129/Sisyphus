"""Drive onto the deck, then stop following the ball before robot braking.

The only changes are to the planned arm motion, the WBC's contact schedule
and its acceleration constraints. Physical contact is never disabled.
"""
from drive import *
from walk import contact_metrics
from wbc import E

@dataclass(frozen=True)
class Finish:
    lead:float=.12
    pull:float=.065
    duration:float=.55
    lift:float=0.
    taper:float=0.
    elbow_guard:float=0.
    elbow_margin:float=.055
    last_lean:float=0.
    hip_shift:float=0.
    previous:float=0.
    follow_release:float=0.

class Landing:
    def __init__(self,sim):
        self.sim=sim
        ref=sim.ref
        self.brake=ref.a.start+ref.duration
        self.at=ref.at;ref.at=self.targets
        self.act=sim.ctl.action;sim.ctl.action=self.control
        self.cost=sim.ctl.cost;sim.ctl.cost=self.augment
        self.opt=Finish()
        self.state=None
    def change(self,opt):
        self.opt=opt
    def targets(self,t):
        base,R,ball,feet,pads,rot,wf,wh=self.at(t)
        opt=self.opt
        dt=t-self.brake+opt.lead
        if dt>=0.:
            w=phase_blend(dt-.5*opt.duration,opt.duration)
            pads[:,0]-=w*opt.pull
            pads[:,2]+=w*opt.lift
            wh*=1.-phase_blend(dt-.5*opt.taper,opt.taper) if opt.taper else 0.
        if opt.last_lean or opt.hip_shift:
            a=phase_blend(t-self.brake+.10,1.1)
            R=R@ry(a*opt.last_lean);base[0]+=a*opt.hip_shift
        return base,R,ball,feet,pads,rot,wf,wh
    def augment(self,A,b,w):
        if self.state is not None:
            d=self.state;self.state=None
            ctl=self.sim.ctl
            idx=np.array([24,31])
            q=d.qpos[idx+1];v=d.qvel[idx]
            bound=ctl.m.jnt_range[idx-5,1]-self.opt.elbow_margin
            rate=self.opt.elbow_guard
            ctl.le(E[idx],rate*rate*(bound-q)-2.*rate*v)
        return self.cost(A,b,w)
    def control(self,d,t):
        self.state=d if self.opt.elbow_guard>0. else None
        if t-self.brake+self.opt.lead>=0.:
            # Ramp interpolation occurs in self.act. Override the end-gain
            # target so it cannot restore actual-ball follow after release.
            self.sim.upper_changes=[(k,a,-a if k=='follow_pos' else b)
                                    for k,a,b in self.sim.upper_changes]
            self.sim.k.follow_pos=self.opt.follow_release
        return self.act(d,t)

def variants(label):
    f=Finish()
    if label=='lead':
        return [replace(f,lead=l,pull=p) for l,p in
                [(.12,.065),(.5,.065),(.9,.065),(0.,.065),(.3,.025),(.15,.115),(.75,.115)]]
    if label=='elbow':
        return [replace(f,lead=l,pull=x,elbow_guard=g,elbow_margin=w)
                for l,x,g,w in [(.25,.06,18.,.055),(.1,.075,24.,.08),(.6,.06,16.,.05),
                                (.05,.06,12.,.065),(.1,.04,20.,.12),(.55,.06,26.,.16)]]
    raise KeyError(label)

def preview(name,source,label,indices=None,start=None):
    metadata=json.loads((OUT/(source+'.json')).read_text())
    p=Crossing(**metadata['crossing'])
    sim=prepare(p);m=sim.m;land=Landing(sim)
    dt=sim.scene.dt
    ix=round((land.brake-1.20 if start is None else start)/dt)
    x=np.load(OUT/(source+'.npz'))
    q,v,u=x['qpos'][ix],x['qvel'][ix],x['ctrl'][ix-1]
    kval=list(sim.upper_changes)
    with (OUT/(name+'.jsonl')).open('x',encoding='utf8') as f:
        for i,opt in enumerate(variants(label)):
            if indices and i not in indices:continue
            sim.d=d=mj.MjData(m);d.time=ix*dt
            d.qpos[:]=q;d.qvel[:]=v;d.ctrl[:]=u;mj.mj_forward(m,d)
            sim.upper_changes=list(kval)
            land.change(opt)
            rows=[]
            for j in range(ix,round(sim.ref.end/dt)):
                t=j*dt
                mj.mj_forward(m,d)
                d.ctrl[:]=sim.action(t)
                mj.mj_forward(m,d)
                pad=np.zeros((2,9));sole=np.zeros((2,2))
                *_,bad=contact_metrics(m,d,pad,sim.labels,sim.sites,sole)
                margin=np.minimum(d.qpos[7:36]-m.jnt_range[1:30,0],m.jnt_range[1:30,1]-d.qpos[7:36])
                rows.append((t,*d.qpos[:3],*d.qpos[36:39],np.linalg.norm(d.qvel[:3]),np.linalg.norm(d.qvel[35:38]),
                             pad.sum(),sole[:,0].sum(),sum(b[1] for b in bad),margin.min(),d.qpos[36]-d.qpos[0]))
                mj.mj_step(m,d)
                if sim.ref.local(d.qpos[:3])[2]<.47 or abs(d.qpos[1])>.28:break
            a=np.asarray(rows)
            b=dict(index=i,settings=asdict(opt),start_s=ix*dt,end_s=j*dt,
                   speed_ball=float(a[-250:,8].max()),speed_body=float(a[-250:,7].max()),
                   palm_last=float(a[-250:,9].max()),min_foot=float(a[:,10].min()),bad=float(a[:,11].max()),
                   margin=float(a[:,12].min()),root_y=float(abs(a[:,2]).max()),ball_y=float(abs(a[:,5]).max()),
                   root_to_ball_x=float(a[-1,13]))
            f.write(json.dumps(b)+'\n');f.flush()
            print(i,*[round(b[k],4) for k in ('end_s','speed_ball','speed_body','palm_last','min_foot','bad','margin','root_to_ball_x')],flush=True)

def full(name,p,label,index,duration=None):
    sim=prepare(p);land=Landing(sim);opt=variants(label)[index];land.change(opt)
    data=sim.run(duration)
    meta=save(name,p,sim,data);meta.update(finish=asdict(opt),method=label,index=index)
    (OUT/(name+'.json')).write_text(json.dumps(meta,indent=2),encoding='utf8')
    return meta

if __name__=='__main__':
    p=argparse.ArgumentParser();options(p);p.add_argument('--group',default='lead')
    p.add_argument('--source');p.add_argument('--indices',nargs='+',type=int);p.add_argument('--start',type=float)
    arg=p.parse_args()
    if arg.source:preview(arg.tag,arg.source,arg.group,arg.indices,arg.start)
    else:
        spec=Crossing(**{k:getattr(arg,k) for k in vars(Crossing())})
        full(arg.tag,spec,arg.group,arg.indices[0] if arg.indices else 0,arg.duration)
