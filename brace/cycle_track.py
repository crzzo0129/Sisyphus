"""Time-varying feedback, tracking and physics-only validation for a periodic stride.

The optimized ground and ball wrenches never enter the forward plant. This script
sends only the 29 joint target positions at a fixed control cadence. State feedback
uses a full simulator observation, including sphere velocity. The sphere orientation
is a gauge; angular velocity is always compared in world coordinates.
"""
from cycle_opt import *

UIDX=np.r_[6:12,0:6,12:15,22:29,15:22]
USIGN=np.r_[[1,-1,-1,1,1,-1]*2,-1,-1,1,[1,-1,-1,1,-1,1,-1]*2]
def swapcontrol(u):
    return u[...,UIDX]*USIGN

def canon(q,v):
    a=q.copy();b=v.copy()
    b[38:41]=matrix(a[39:43])@b[38:41]
    a[39:43]=[1.,0.,0.,0.]
    return a,b

def residual(m,q,v,q0,v0):
    e=np.empty(82)
    mj.mj_differentiatePos(m,e[:41],1.,q0,q)
    e[38:41]=0.
    e[41:]=v-v0
    e[79:82]=matrix(q[39:43])@v[38:41]-matrix(q0[39:43])@v0[38:41]
    return e

def spl(x,times):
    return CubicSpline(times,np.concatenate([x,x[:1]],axis=0),bc_type='periodic')

class Cycle:
    def __init__(self,name='trial1',dt=.002,step=.02,preload=.00017,ball=.00002,maker=None):
        self.c,self.y=Periodic.load(DYNAMIC/(name+'.npz'))
        self.name=name
        c=self.c
        self.p=p=c.plan
        self.m,self.d,_=make(c.case,True,dt) if maker is None else maker(c.case,True,dt)
        self.dt=dt
        self.k=round(step/dt)
        self.N=round(p.period*2/step)
        self.step=step
        assert abs(self.k*dt-step)<1e-6 and abs(self.N*step-2*p.period)<1e-6
        self.shift=p.speed*p.period*2
        self.idtorso=self.m.geom('chest_pad' if p.vest else p.contact_geom).id
        self.torso=self.m.geom_bodyid[self.idtorso]
        self.feet=np.array([self.m.geom(i+'_foot').id for i in ('left','right')])
        self.floor=self.m.geom('floor').id
        self.ball=self.m.geom('ball').id
        self.low,self.high=self.m.actuator_ctrlrange.T
        X,xb=c.unpack(self.y)
        a=c.evaluate(self.y,True)
        cyc=np.arange(c.n*2+1)*c.dt
        self.xb=xb
        self.cubic=spl(np.vstack([X,mirror(X)]),cyc)
        self.ucs=spl(np.vstack([a['ctrl'],swapcontrol(a['ctrl'])]),cyc)
        self.tim=t=np.arange(self.N)*step
        self.q=np.stack([self.pose(ti) for ti in t])
        self.v=np.stack([self.velocity(ti) for ti in t])
        self.q[:,2]-=preload
        self.q[:,38]-=ball
        self.q[:,36]-=.00006
        self.u=np.clip(self.ucs(self.tim+step*.5),self.low,self.high)
        self.x0=self.q[0].copy(),self.v[0].copy()
        self.qstart=self.q.copy();self.vstart=self.v.copy();self.ustart=self.u.copy()
        self.K=np.zeros((self.N,29,82))
        self.feed=self.u*0
        self.W=np.eye(82)
        self.reg=1.

    def shell(self,time=.012):
        """Ball-robot contact softness only. Explicit foot/floor and ball/floor contact parameters stay intact."""
        self.m.geom_solref[self.ball,0]=time
        self.m.geom_solref[self.m.geom_contype & 2 != 0,0]=time
        self.soft=float(time)
        return self

    def padding(self,ref,imp,friction_ref=None,geom=None,friction=None):
        """Set only the active brace-to-stone pair, leaving sole and palm pairs intact."""
        if friction_ref:
            name=self.m.geom(self.idtorso).name
            if geom and name!=geom:raise ValueError(f'Expected {name}, received {geom}')
            self.padding_spec=dict(ref=list(ref),imp=list(imp),friction_ref=list(friction_ref),geom=name)
            if friction is not None:self.padding_spec['friction']=float(friction)
            self.m,self.d,_=make(self.c.case,True,self.dt,brace_pair=self.padding_spec)
            self.low,self.high=self.m.actuator_ctrlrange.T
            self.shell(getattr(self,'soft',.006))
            return self
        if not self.p.vest:
            raise ValueError('Use the explicit contact pair option for unpadded torso contacts')
        gid=self.idtorso
        self.m.geom_priority[gid]=1
        self.m.geom_solref[gid,:]=ref
        self.m.geom_solimp[gid,:len(imp)]=imp
        self.padding_spec={'ref':list(ref),'imp':list(imp)}
        return self

    def pose(self,t):
        z=self.cubic(t)
        q=self.c.qstate.copy()
        q[:3]=z[:3]
        q[3:7]=quat(z[3],z[4],z[5]+(math.pi if self.c.back else 0.))
        q[7:22]=z[6:21]
        if self.c.arms is not None:q[22:36]=self.c.arm_curve(t)
        q[36]=self.xb
        q[[0,36]]+=t*self.p.speed
        q[39:43]=[1.,0.,0.,0.]
        return q

    def velocity(self,t):
        v=np.empty(41); eps=1e-5
        mj.mj_differentiatePos(self.m,v,2*eps,self.pose(t-eps),self.pose(t+eps))
        v[39]=self.p.speed/R
        return v

    def ref(self,i):
        cyc,k=divmod(i,self.N)
        q=self.q[k].copy()
        q[[0,36]]+=self.shift*cyc
        return q,self.v[k]

    def start(self,q,v,u):
        m,d=self.m,self.d
        mj.mj_resetData(m,d)
        d.qpos[:]=q;d.qvel[:]=v;d.ctrl[:]=u
        return d

    def step_map(self,q,v,u):
        d=self.start(q,v,u)
        mj.mj_step(self.m,d,nstep=self.k)
        return canon(d.qpos,d.qvel)

    def sample(self,k,q=None,v=None,u=None,epsilon=2e-6,method='power'):
        m,d,nstep=self.m,self.d,self.k
        if q is None:q=self.q[k]
        if v is None:v=self.v[k]
        if u is None:u=self.u[k]
        q,v=canon(q,v)
        q1,v1=self.step_map(q,v,u)
        if method.startswith('power') or method=='chain':
            A=np.eye(82);B=np.zeros((82,29))
            a=A.copy();b=B.copy()
            self.start(q,v,u)
            if method.startswith('power'):
                advance=nstep//2 if len(method)==5 else int(method[5:])
                if advance:mj.mj_step(m,d,nstep=advance)
                mj.mjd_transitionFD(m,d,epsilon,1,a,b,None,None)
            for i in range(nstep):
                if method=='chain':
                    mj.mjd_transitionFD(m,d,epsilon,0,a,b,None,None)
                    mj.mj_step(m,d)
                B=a@B+b; A=a@A
            A[38:41,:]=0.;A[:,38:41]=0.;B[38:41,:]=0.
        else:
            Y=np.empty((82,111))
            dv=np.zeros(41)
            for j in range(111):
                if 38<=j<=40:
                    Y[:,j]=0.
                    continue
                def diff(h):
                    qq=q.copy();vv=v.copy();uu=u.copy()
                    if j<41:
                        dv[j]=h
                        mj.mj_integratePos(m,qq,dv,1.)
                        dv[j]=0.
                    elif j<82:vv[j-41]+=h
                    else:uu[j-82]+=h
                    return residual(m,*self.step_map(qq,vv,uu),q1,v1)
                Y[:,j]=diff(epsilon)/epsilon if method=="fd" else (diff(epsilon)-diff(-epsilon))/(2*epsilon)
            A=Y[:,:82];B=Y[:,82:]
        defect=residual(m,q1,v1,*self.ref(k+1))
        return A,B,defect

    def linearize(self,method='power',epsilon=2e-6):
        tic=perf_counter()
        self.A,self.B,self.drift=map(np.stack,zip(*(self.sample(k,method=method,epsilon=epsilon) for k in range(self.N))))
        print("linearize",method,round(perf_counter()-tic,2),"s",
              "A/B max",round(abs(self.A).max(),1),round(abs(self.B).max(),1),
              "peak defect q/v",round(abs(self.drift[:,:38]).max(),5),round(abs(self.drift[:,41:]).max(),2),flush=True)
        return self.A,self.B,self.drift

    def costs(self,reg=1.,feet=1.,chest=1.,base=1.,ball=1.,arms=1.,ankle=1.,hands=1.):
        jt=np.r_[[.12,.10,.10,.20,.12,.095]*2,.13,.095,.105,np.full(14,.2/arms)]
        jt[[4,10]]/=ankle
        vt=np.r_[[1.1,.95,1.3,1.8,1.4,1.2]*2,2.,1.1,1.2,np.full(14,1.55/arms)]
        qtol=np.r_[np.array([.065,.035,.035,.070,.090,.085])/base,jt,np.array([.060,.050,.1])/ball,np.full(3,1e7)]
        vtol=np.r_[np.array([.30,.22,.25,.8,.6,.8])/base,vt,np.array([.16,.18,.4,1.,.65,1.])/ball]
        Q=np.diag(1./np.r_[qtol,vtol]**2)
        self.Q=np.tile(Q,(self.N,1,1))
        W=np.r_[[.085,.085,.085,.10,.17,.24]*2,.075,.070,.078,np.full(14,.08)]
        if self.p.pads:W[[19,20,21,26,27,28]]=.32
        self.R=np.diag(reg/W**2)
        for k in range(self.N):
            d=self.start(self.qstart[k],self.vstart[k],self.ustart[k])
            m=self.m
            mj.mj_fwdPosition(m,d)
            for geom in self.feet:
                p=d.geom_xpos[geom]-.008*d.geom_xmat[geom].reshape(3,3)[:,2]
                swing=p[2]>.002
                j=np.zeros((3,41));r=j.copy()
                mj.mj_jac(m,d,j,r,p,m.geom_bodyid[geom])
                posf=j*feet/np.array([.019,.018,.007])[:,None]
                rotf=r*feet/np.array([.10,.094,.115])[:,None]
                velf=j*feet/np.array([.28,.26,.22])[:,None]
                self.Q[k,:41,:41]+=posf.T@posf+rotf.T@rotf
                self.Q[k,41:,41:]+=velf.T@velf*(.35 if swing else 1.)
            cp=np.empty(6)
            mj.mj_geomDistance(m,d,self.idtorso,self.ball,2.,cp)
            mj.mj_jac(m,d,j,None,cp[:3],self.torso)
            j[:,35:38]-=np.eye(3)
            posf=j*chest/np.array([.013,.029,.045])[:,None]
            velf=j*chest/np.array([.15,.39,.39])[:,None]
            self.Q[k,:41,:41]+=posf.T@posf
            self.Q[k,41:,41:]+=velf.T@velf
            if self.p.pads and hands>0.:
                for side in ('left','right'):
                    gid=m.geom(side+'_pad_4').id
                    n=d.geom_xmat[gid].reshape(3,3)[:,0]
                    p=d.geom_xpos[gid]+.016*n
                    mj.mj_jac(m,d,j,r,p,m.geom_bodyid[gid])
                    j[:,35:38]-=np.eye(3)
                    ph=(n@j)*hands/.004
                    h=np.cross(r.T,n).T+(np.eye(3)-np.outer(n,n))@j/.72
                    phv=ph*.030
                    self.Q[k,:41,:41]+=np.outer(ph,ph)+h.T@h*(hands/.035)**2
                    self.Q[k,41:,41:]+=np.outer(phv,phv)+h.T@h*(hands/1.5)**2
        self.reg=reg
        return self.Q,self.R

    def riccati(self,repeats=10,discount=.995,affine=True,**kwargs):
        Q,R=self.costs(**kwargs)
        P=Q[0].copy();g=np.zeros(82)
        K=self.K;feed=self.feed
        for _ in range(repeats):
            for k in range(self.N-1,-1,-1):
                A=self.A[k]; B=self.B[k]; D=self.drift[k]
                V=P*discount
                b=discount*g+V@D
                L=B.T@V
                K[k]=np.linalg.solve(R+L@B,L@A)
                feed[k]=-np.linalg.solve(R+L@B,B.T@b) if affine else 0.
                C=A-B@K[k]
                P=Q[k]+C.T@V@C+K[k].T@R@K[k]
                P=.5*(P+P.T)
                g=C.T@b if affine else g
        return self.K,self.feed

    def run(self,t=2.,feedback=1.,affine=1.,gauge=0.,verbose=0,start=None,speed=None,phase=0,audit=None):
        m,d=self.m,self.d
        if start is None:
            start=self.x0 if not phase else self.ref(phase)
        self.start(start[0],start[1],self.u[phase%self.N])
        if speed is not None:d.qvel[:]*=speed
        logs=[]; initial=d.qpos.copy()
        for i in range(round(t/self.step)):
            k=(i+phase)%self.N
            target,vel=self.ref(i+phase)
            e=residual(m,d.qpos,d.qvel,target,vel)
            e[[0,35]]-=gauge*e[0]
            du=affine*self.feed[k]-feedback*self.K[k]@e
            d.ctrl[:]=np.clip(self.u[k]+du,self.low,self.high)
            if audit is not None:audit(self,i,True)
            logs.append(dict(time=d.time,qpos=d.qpos.copy(),qvel=d.qvel.copy(),ctrl=d.ctrl.copy(),err=e.copy(),du=du.copy()))
            if audit is None:mj.mj_step(m,d,nstep=self.k)
            else:
                for j in range(self.k):
                    mj.mj_step(m,d)
                    audit(self,i,False)
            if verbose and i%verbose==0:
                print(round(d.time,2),'xyz',np.round(e[:3],3),'rot',np.round(e[3:6],3),
                  'ball',np.round(d.qpos[36]-initial[36],3),np.round(d.qpos[37],3),
                  'vel',np.round(d.qvel[35:37],2),
                  'du',round(abs(du).max(),2),'ncon',d.ncon,flush=True)
            if abs(e[2])>.18 or abs(e[1])>.22 or np.linalg.norm(e[3:6])>.85 or abs(e[35])>.40:break
        z={k:np.asarray([l[k] for l in logs]) for k in logs[0]}
        e=z['err']
        dx=d.qpos[36]-initial[36]
        dy=d.qpos[37]-initial[37]
        print(f"time={d.time:.2f}  ball={dx:.3f},{dy:.3f}m  speed={dx/d.time:.3f}m/s  err xy/z/rpy={np.max(abs(e[:,:6]),axis=0).round(3)}  du={abs(z['du']).max():.3f}",flush=True)
        return z

    def save(self,name):
        np.savez_compressed(DYNAMIC/(name+'.npz'),source=self.name,dt=self.dt,step=self.step,q=self.q,v=self.v,u=self.u,
                           K=self.K,feed=self.feed,x0=self.x0[0],v0=self.x0[1],shift=self.shift,
                           soft=getattr(self,'soft',.006),padding_spec=json.dumps(getattr(self,'padding_spec',None)))

    @classmethod
    def load(cls,name,dt=None,maker=None):
        a=np.load(DYNAMIC/(name+'.npz'))
        obj=cls(str(a['source']),float(a['dt']) if dt is None else dt,float(a['step']),maker=maker)
        for k in ['q','v','u','K','feed']:setattr(obj,k,a[k])
        obj.x0=a['x0'],a['v0']
        obj.shift=float(a['shift'])
        if 'soft' in a:obj.shell(float(a['soft']))
        if 'padding_spec' in a:
            spec=json.loads(str(a['padding_spec']))
            if spec:obj.padding(**spec)
        return obj

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',default='trial1')
    ap.add_argument('--method',default='power')
    ap.add_argument('--name')
    ap.add_argument('--reg',type=float,default=1.)
    ap.add_argument('--step',type=float,default=.02)
    ap.add_argument('--time',type=float,default=4.)
    args=ap.parse_args()
    s=Cycle(args.source,step=args.step)
    s.run(.8,feedback=0,verbose=4)
    s.linearize(args.method)
    s.riccati(reg=args.reg)
    for afl in (0.,.5,1.):s.run(args.time,affine=afl,verbose=6 if afl==1 else 0)
    if args.name:s.save(args.name)
