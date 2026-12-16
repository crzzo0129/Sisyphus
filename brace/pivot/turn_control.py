"""One shot from rest. The controlled plant has floating pelvis and floating ball."""
from scene import *

def expand(x):
    return np.concatenate([x[:3],toquat(mat(x[3],x[4],0.)@mat(0.,0.,x[5])),x[6:35],
                           [x[47],0.,R,1.,0.,0.,0.]])

from cycle_track import Cycle,residual
from mission import linearize_route
from types import SimpleNamespace
from collections import Counter

@dataclass(frozen=True)
class Motion:
    move:float=4.
    start:float=1.
    settle:float=2.
    sole:float=.00011
    floor:float=.00003
    press:float=.00065
    inv:float=1.
    reg:float=.8
    ankle:float=2.
    feet:float=1.
    chest:float=.4
    base:float=1.
    ball:float=1.5
    arms:float=1.
    hands:float=1.
    affine:float=.82
    discount:float=.995
    feedback:float=1.
    power:str='power'
    ramp:float=0.

def read(name):
    return json.loads((OUT/(name+'.json')).read_text(encoding='utf8'))

def readpath(name,start=0,end=None):
    r=read(name)
    return Task(**r['task']),r['path'][start:end]

def slope(a):return np.clip(a,0.,1.)

def smooth(a):
    z=slope(a);return (10.+(6.*z-15.)*z)*z**3

def schedule(a,window):
    if window<=0:return smooth(a)
    z=slope(a);w=min(window,.4999)
    y=np.minimum(z,1.-z)
    p=np.where(y<w,.5*(y-w/np.pi*np.sin(y*np.pi/w)),y-.5*w)/(1.-w)
    return np.where(z>.5,1.-p,p)

def split(p):
    return np.array([r['x'] for r in p]),np.array([r['u'] for r in p])

def curve(p,task,mo):
    x,u=split(p)
    t=np.arange(round((mo.start+mo.move+mo.settle)/task.tick))*task.tick
    mid=t+.5*task.tick
    tim=np.array([row.get('s',i) for i,row in enumerate(p)],float)
    tim=(tim-tim[0])/(tim[-1]-tim[0])
    xx=CubicSpline(tim,x)
    uu=CubicSpline(tim,u)
    path=lambda t:np.stack([expand(z) for z in xx(schedule((t-mo.start)/mo.move,mo.ramp))])
    q=path(t);u=uu(schedule((mid-mo.start)/mo.move,mo.ramp))
    q[:,2]-=mo.sole
    q[:,38]-=mo.floor
    q[:,36]-=mo.press
    return t,q,u

class Control(Cycle):
    def __init__(self,task,p,mo,gen=curve,maker=make_turn):
        self.task,self.mo=task,mo
        self.p=SimpleNamespace(pads=True)
        self.m,self.d,self.geoms=maker(task,True)
        m=self.m
        self.names=[m.geom(i).name for i in range(m.ngeom)]
        self.dt,self.step=task.dt,task.tick
        self.k=round(self.step/self.dt)
        assert abs(self.k*self.dt-self.step)<1e-10
        self.torso=m.body('torso_link').id
        self.idtorso=m.geom('chest_pad').id
        self.feet=np.array([m.geom(k+'_foot').id for k in ('left','right')])
        self.floor=m.geom('floor').id
        self.ball=m.geom('ball').id
        self.limits=m.jnt_actfrcrange[1:30,1]
        self.low,self.high=m.actuator_ctrlrange.T
        self.shift=0.
        self.tim,self.q,self.u=gen(p,task,mo)
        self.N=len(self.tim)
        self.v=np.zeros((self.N,41))
        for i in range(1,self.N-1):
            mj.mj_differentiatePos(m,self.v[i],2*self.step,self.q[i-1],self.q[i+1])
        self.a=np.gradient(self.v,self.step,axis=0)
        self.v[:,38:41]=0.
        self.du=np.zeros_like(self.u)
        if mo.inv:
            e=np.zeros(41)
            kp=m.actuator_gainprm[:,0]
            ids=np.where(np.any(np.abs(self.v)+np.abs(self.a)>1e-8,axis=1))[0]
            for i in ids:
                d=self.start(self.q[i],self.v[i],self.u[i])
                mj.mj_fwdPosition(m,d);mj.mj_fwdVelocity(m,d)
                d.qacc[:]=self.a[i];mj.mj_rne(m,d,1,e)
                e+=m.dof_armature*self.a[i]+m.dof_damping*self.v[i]+m.dof_frictionloss*np.tanh(self.v[i]/.05)
                d.qvel[:]=0.;mj.mj_fwdVelocity(m,d)
                self.du[i]=(e[6:35]-d.qfrc_bias[6:35])/kp
            self.u+=mo.inv*self.du
        self.u=np.clip(self.u,self.low,self.high)
        self.qstart=self.q.copy();self.vstart=self.v.copy();self.ustart=self.u.copy()
        self.x0=self.q[0].copy(),self.v[0].copy()
        self.feed=self.u*0.
        self.K=np.zeros((self.N,29,82))
        self.reg=1.;self.W=np.eye(82)
        self.setkeys()
    def setkeys(self):
        self.keys=[]
        for i in range(self.N):
            j=min(i+1,self.N-1)
            self.keys.append(hash(self.q[i].tobytes()+self.v[i].tobytes()+self.u[i].tobytes()+
                             self.q[j].tobytes()+self.v[j].tobytes()))
    def ref(self,i):
        i=min(i,self.N-1)
        return self.q[i],self.v[i]
    def setgain(self,mo=None):
        if mo is None:mo=self.mo
        else:self.mo=mo
        return self.riccati(repeats=1,discount=mo.discount,
                  reg=mo.reg,ankle=mo.ankle,feet=mo.feet,chest=mo.chest,base=mo.base,
                  ball=mo.ball,arms=mo.arms,hands=mo.hands)
    def fit(self,epsilon=2e-7,power=None):
        linearize_route(self,epsilon=epsilon,power=power if power else None)
        self.setgain()
        return self
    def simulate(self,name=None,verbose=0,record=True,show=True,initial=None,**overrides):
        opts={'feedback':self.mo.feedback,'affine':self.mo.affine}|overrides
        rec=Recorder(self) if record else None
        z=self.run(t=self.N*self.step,verbose=verbose,start=initial,audit=rec,**opts)
        if not record:return z
        rec.report(show)
        if name:rec.save(name)
        return rec
    def save_parameters(self,name):
        np.savez_compressed(OUT/(name+'_feedback.npz'),task=json.dumps(asdict(self.task)),motion=json.dumps(asdict(self.mo)),
              q=self.q,v=self.v,u=self.u,K=self.K,feed=self.feed,q0=self.x0[0],v0=self.x0[1])

def longest(b):
    a=np.flatnonzero(np.diff(np.r_[0,b.astype(int),0])!=0).reshape(-1,2)
    return int(np.max(a[:,1]-a[:,0],initial=0))

def asyaw(B):
    return np.degrees(np.unwrap(np.arctan2(B[...,1,0],B[...,0,0]),axis=0))

class Recorder:
    def __init__(self,s):
        self.s=s
        self.m=s.m
        self.dt=s.dt
        n=s.N*s.k
        self.k=0
        self.t=np.arange(n+1)*s.dt
        self.qpos=np.zeros((n+1,43));self.qvel=np.zeros((n+1,41));self.ctrl=np.zeros((n,29))
        self.tau=np.zeros_like(self.ctrl)
        self.foot=np.zeros((n,2,6));self.pressure=np.zeros((n,len(s.names)))
        self.sole=np.zeros((n,2,3));self.fr=np.zeros((n,2,3,3))
        self.inv=np.zeros((n,3,3));self.undesired=Counter();self.penetration=Counter()
        self.ft=np.empty(6)
        self.qpos[0],self.qvel[0]=s.x0
        self.external=False
    def __call__(self,s,i,begin):
        d,m=s.d,s.m
        if begin:
            if i==0:self.qpos[0],self.qvel[0]=d.qpos,d.qvel
            return
        k=self.k;self.k+=1
        if np.any(d.qfrc_applied) or np.any(d.xfrc_applied):self.external=True
        self.qpos[k+1]=d.qpos;self.qvel[k+1]=d.qvel;self.ctrl[k]=d.ctrl
        self.tau[k]=d.qfrc_actuator[6:35]
        self.inv[k]=d.xmat[s.torso].reshape(3,3)
        A=self.fr[k]=d.geom_xmat[s.feet].reshape(2,3,3)
        self.sole[k]=d.geom_xpos[s.feet]-.008*A[:,:,2]
        for j,c in enumerate(d.contact):
            mj.mj_contactForce(m,d,j,self.ft)
            if self.ft[0]<=0.:continue
            a,b=c.geom
            if s.floor==b:a,b=b,a;sign=-1.
            else:sign=1.
            key=s.names[a]+'|'+s.names[b]
            self.penetration[key]=max(self.penetration[key],-float(c.dist))
            if s.floor==a:
                if b==s.ball:continue
                if b in s.feet:
                    side=int(b==s.feet[1])
                    f=sign*(self.ft[:3]@c.frame.reshape(3,3))
                    self.foot[k,side,:3]+=f
                    self.foot[k,side,3:]+=np.cross(c.pos-self.sole[k,side],f)
                    continue
            if s.ball in (a,b):
                self.pressure[k,b if a==s.ball else a]+=self.ft[0]
                continue
            self.undesired[key]+=self.ft[0]*self.dt
    def report(self,show=True):
        s=self.s;m=s.m
        n=self.k
        q,v=self.qpos[:n+1],self.qvel[:n+1]
        p=self.pressure[:n];force=p.sum(axis=1)
        tv=np.array([matrix(r) for r in q[:n,3:7]])
        torso=asyaw(self.inv[:n]);pelvis=asyaw(tv)
        f=self.sole[:n];fy=asyaw(self.fr[:n])
        dh=np.linalg.norm(f[:,:,:2]-f[0,:,:2],axis=2)
        fz=self.foot[:n,:,2]
        dx=q[:,36:39]-q[0,36:39]
        lim=s.limits
        last=slice(max(0,n-round(.5/self.dt)),n)
        speed=np.linalg.norm(v[:,35:38],axis=1)
        lz=self.tau[:n]/lim
        sat=np.minimum(self.ctrl[:n]-s.low,s.high-self.ctrl[:n])
        delta=np.minimum(q[:,7:36]-s.low,s.high-q[:,7:36])
        rep=dict(steps=n,target=s.N*s.k,duration=n*self.dt,external=self.external,
              start_speeds=np.max(abs(v[0])),end_speed=speed[-1],peak_speed=max(speed),tail_speed=max(speed[last]),
              torso_deg=[torso[0],torso[-1]],pelvis_deg=[pelvis[0],pelvis[-1]],foot_deg=[fy[0],fy[-1]],
              sphere_mm=dx[-1]*1e3,peak_sphere_mm=np.max(abs(dx),axis=0)*1e3,tail_sphere_mm=np.ptp(dx[last],axis=0)*1e3,
              max_foot_drift_mm=1e3*np.max(dh,axis=0),foot_force_min=fz.min(axis=0),foot_force_mean=fz.mean(axis=0),
              force=[force.min(),force.mean(),force.max()],tail_force=force[last].mean(),
              low_load_fraction=np.mean(force<5.),longest_low_load_ms=1000*self.dt*longest(force<5.),
              detached_fraction=np.mean(force<1e-6),longest_detached_ms=1000*self.dt*longest(force<1e-6),
              impulses_Ns={s.names[i]:float(j) for i,j in enumerate(p.sum(axis=0)*self.dt) if j>1e-7},
              other_impulses_Ns=dict(self.undesired),max_penetration_mm={k:1e3*v for k,v in self.penetration.items()},
              tau_ratio=max(np.max(lz),-np.min(lz)),saturation_fraction=np.mean(sat.min(axis=1)<1e-6),
              min_joint_margin=np.min(delta),max_joint_vel=np.max(abs(v[:,6:35])),end_joint_vel=np.max(abs(v[-1,6:35])))
        self.rep=rep
        if show:
            print('angles',np.round([torso[0],torso[-1],pelvis[0],pelvis[-1]],2),
                 'force',np.round(rep['force'],2),'low',round(rep['low_load_fraction'],4),
                 'drift_mm',np.round(rep['peak_sphere_mm'],2),'foot',np.round(rep['max_foot_drift_mm'],2),
                 'tail_speed',round(rep['tail_speed'],4),'lim',np.round([rep['tau_ratio'],rep['min_joint_margin'],rep['saturation_fraction']],3),flush=True)
            print('impulses',dict((k,round(v,3)) for k,v in rep['impulses_Ns'].items()),'other',rep['other_impulses_Ns'],flush=True)
        return rep
    def save(self,name):
        n=self.k
        z={k:getattr(self,k)[:n+int(k in ('t','qpos','qvel'))] for k in
          ('t','qpos','qvel','ctrl','tau','sole','fr','inv','foot','pressure')}
        s=self.s
        np.savez_compressed(OUT/(name+'.npz'),**z,names=s.names,task=json.dumps(asdict(s.task)),motion=json.dumps(asdict(s.mo)))
        dump(OUT/(name+'_report.json'),dict(task=asdict(s.task),motion=asdict(s.mo),summary=self.rep))
