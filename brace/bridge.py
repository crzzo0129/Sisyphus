"""Double-support approach and braking trajectories for a rolling periodic solution.

Knot order runs from rest to gait phase zero. sign=-1 reverses *time order*
when solving for the deceleration, never the physical direction of sphere spin.
The sphere acceleration and all robot velocities are included in inverse
dynamics. The forward simulator never receives either the contact loads or any
base wrench. The terminal static contact has no tangential preload by default.
"""
from cycle_track import *
from scipy.interpolate import CubicHermiteSpline

class Bridge:
    def __init__(self,s,sign=1,n=7,dt=.04,drag=.35,phase=0.):
        self.s=s;self.sign=sign;self.n=n;self.dt=dt
        self.c=c=s.c
        self.p=p=s.p
        self.drag=drag
        self.upper=.877 if p.direction<0 and not p.head and p.contact_geom!='back_guard' else p.contact_limit
        self.m,self.d=c.m,c.d
        self.b=self.m.geom('ball').id
        self.ref,self.xb=c.unpack(s.y)
        self.phase=phase
        self.fixed=s.cubic(phase).copy()
        self.fixed[0]+=phase*p.speed
        self.xb+=phase*p.speed
        load=path(p,abs(phase)/p.period)[1]
        if phase<0:load=load[::-1]
        self.fixed[21:27]*=load[0]
        self.fixed[27:]*=load[1]
        self.start=np.r_[self.fixed,self.xb]
        self.scale=np.r_[c.scales,.10]
        self.weights=np.r_[c.qscale,.08]
        self.angle0=s.pose(phase)
        self.vel0=s.velocity(phase)
        self.terminal=np.zeros_like(self.vel0)
        mj.mj_differentiatePos(self.m,self.terminal,sign*dt,s.pose(phase-sign*dt),self.angle0)
        self.terminal[39]=self.terminal[35]/R
        self.foot=path(p,0.)[0]
        self.T=n*dt
        self.t=np.arange(n+1)*dt
        self.u=self.t/self.T
        self.dx=(self.u**3-.5*self.u**4-.5)*sign*self.T
        self.target=self.dx[:,None]*self.vel0[:21]+self.start[:21]
        # Let lateral sway and rotations originate near the balanced phase-zero
        # orientation. Linear extrapolation by T/2 would load one side of the shell.
        lateral=np.r_[1,3,5,7,8,11,13,14,17,18,19]
        self.target[:,lateral]=self.start[lateral]+(self.u**2*(self.u-1)*sign*self.T)[:,None]*self.vel0[lateral]
        self.xball=self.xb+self.dx*p.speed
        self.vball=p.speed*(3*self.u**2-2*self.u**3)
        self.xgrid=self.start+np.zeros((n,34))
        self.xgrid[:,:21]=self.target[:n]
        self.xgrid[:,-1]=self.xball[:n]
        self.hands=p.hand_share>0. and p.pads
        if self.hands:
            self.xgrid=np.column_stack([self.xgrid,np.tile(self.angle0[22:36],(n,1))])
            self.start=np.r_[self.start,self.angle0[22:36]]
            self.scale=np.r_[self.scale,np.full(14,.35)]
        self.nvar=len(self.start)
        self.qall=np.tile(self.angle0,(n+1,1))
        self.wx=np.r_[50.,30.,70.,1.7,5.,3.]
        self.weight=1.
        self.iter=0
        self.jac=c.jacp
        self.jacr=c.jacr
        self.ctrl_gain=c.kp
        self.jlo,self.jhi=c.lim
        self.G=-self.m.opt.gravity
        self.u0=s.ucs(phase)
        self.anchor=None
        self.upper_shell_vertices=None
        self.neck_gap=.002

    def pack(self,X):
        return ((X-self.xgrid)/self.scale).reshape(-1)
    def unpack(self,y):
        return np.vstack([self.xgrid+y.reshape(self.n,self.nvar)*self.scale,self.start])

    def kinematics(self,X):
        m=self.m
        q=self.qall.copy()
        q[:,:3]=X[:,:3]
        q[:,7:22]=X[:,6:21]
        q[:,36]=X[:,33]
        if self.hands:q[:,22:36]=X[:,34:48]
        for k,u in enumerate(X):
            q[k,3:7]=quat(u[3],u[4],u[5]+(math.pi if self.c.back else 0.))
        v=np.zeros((len(q),41));a=v.copy()
        for k in range(self.n):
            mj.mj_differentiatePos(m,v[k+1],self.dt,q[k],q[k+1])
        v[:,39]=v[:,35]/R
        a[1:-1]=(v[2:]-v[1:-1])/self.dt
        v[1:-1]=.5*(v[1:-1]+v[2:])
        v*=self.sign
        return q,v,a

    def evaluate(self,y,capture=False,first=False):
        p,c,m,d=self.p,self.c,self.m,self.d
        X=self.unpack(y)
        qs,vs,acc=self.kinematics(X)
        rows=[];saved=[]
        inv=np.zeros(41);cf=np.empty(6)
        for k,u in enumerate(X[:1] if first else X):
            q,v,a=qs[k],vs[k],acc[k]
            d.qpos[:]=q;d.qvel[:]=v
            mj.mj_fwdPosition(m,d);mj.mj_fwdVelocity(m,d)
            d.qacc[:]=a
            mj.mj_rne(m,d,1,inv)
            inv+=m.dof_armature*a+m.dof_damping*v+c.fric*np.tanh(v/.05)
            gap=mj.mj_geomDistance(m,d,c.torso,self.b,2.,cf)
            cp=cf[:3]
            rel=cp-q[36:39]
            n=-rel/(R+gap)
            mj.mj_jac(m,d,self.jac,None,cp,c.torso_body)
            vb=v[35]
            vp=self.jac@v
            slip=vb*np.array([1+rel[2]/R,0.,-rel[0]/R])-vp
            slip-=n*(n@slip)
            if k==0:
                # Conservative preload inside the static friction cone.
                extrap=np.array([0.,0.,1.])
                extrap-=n*(n@extrap)
                drag=self.drag
                fdir=n-p.mu*drag*extrap/np.linalg.norm(extrap)
                roll=p.rho*drag
            else:
                fdir=n-p.mu*slip/math.sqrt(slip@slip+.006**2)
                roll=p.rho*math.tanh(vb/.010)
            denom=cp[2]*fdir[0]-(rel[0]-roll)*fdir[2]
            handerr=[]
            if self.hands:
                denom*=1.-p.hand_share
                fdir*=1.-p.hand_share
                generalized=self.jac.T@fdir
                for gid in c.handids:
                    axis=d.geom_xmat[gid].reshape(3,3)[:,0]
                    palm=d.geom_xpos[gid]+.016*axis
                    r=palm-q[36:39]
                    radius=np.linalg.norm(r)
                    hn=-r/radius
                    handerr.extend([(radius-R)/.0009,*((axis-hn)/.022)])
                    mj.mj_jac(m,d,self.jac,None,palm,m.geom_bodyid[gid])
                    hslip=np.array([vb*(1.+r[2]/R),0.,-vb*r[0]/R])-self.jac@v
                    hslip-=np.dot(hslip,hn)*hn
                    if k==0:
                        vert=np.array([0.,0.,1.])-hn*hn[2]
                        hd=hn-MU_HAND*self.drag*vert/np.linalg.norm(vert)
                    else:
                        hd=hn-MU_HAND*hslip/np.sqrt(hslip@hslip+.006**2)
                    hd*=p.hand_share*.5
                    denom+=palm[2]*hd[0]-(r[0]-roll)*hd[2]
                    generalized+=self.jac.T@hd
                    fdir+=hd
            normal=p.mass*(R*(self.G[0]+1.4*a[35])+roll*self.G[2])/max(.25,denom)
            push=fdir*normal
            inv+=generalized*normal if self.hands else self.jac.T@push
            wrench=u[21:33].reshape(2,6)
            fmat=d.geom_xmat[c.foot].reshape(2,3,3)
            fpos=d.geom_xpos[c.foot]-.008*fmat[:,:,2]
            for i,(pt,load) in enumerate(zip(fpos,wrench)):
                mj.mj_jac(m,d,self.jac,self.jacr,pt,c.sole_bodies[i])
                inv-=self.jac.T@load[:3]+self.jacr.T@load[3:]
            rpy=np.stack([fmat[:,2,1],-fmat[:,2,0],fmat[:,1,0]],axis=1)*p.direction
            ctrl=q[7:36]+inv[6:35]/c.kp
            xgap=np.minimum(q[7:36]-self.jlo,self.jhi-q[7:36])
            ugap=np.minimum(ctrl-self.jlo,self.jhi-ctrl)
            xy=np.linalg.norm(wrench[:,:2],axis=1)
            fz=wrench[:,2]
            wrench_cap=np.maximum(0.,abs(wrench[:,3:])-np.maximum(fz,0.)[:,None]*[.016,.066,.022])
            clearance=np.array([mj.mj_geomDistance(m,d,i,self.b,.20,None) for i in c.nearids])
            contact_z=d.xmat[c.torso_body].reshape(3,3)[:,2]@n
            eq=np.concatenate([inv[:6]/c.rscale,[gap/.00045],
                    ((fpos-self.foot)/[.00065,.00075,.00040]).ravel(),
                    (rpy/[.006,.008,.023]).ravel(),
                    [push[1]/(.18 if k==0 else 14.)],np.minimum(fz-(6. if k>=self.n-1 else 30.),0.)/2.,
                    np.maximum(xy-(p.mu_foot-min(.045,p.traction_margin))*fz,0.)/2.,
                    (wrench_cap/[.14,.4,.35]).ravel(),
                    np.minimum(xgap-min(.027,p.ang_margin),0.)/.005,
                    np.minimum(ugap-min(.032,p.ctrl_margin),0.)/.015,
                    np.maximum(abs(inv[6:35])/(c.tau_max*.88)-1.,0.)/.02,
                    np.minimum(clearance-c.gap_min,0.)/.001,
                    [max(0.,contact_z-self.upper)/.0015,max(0.,30.-normal)/3.,
                     max(0.,-vb)/.002,max(0.,-slip[2])/.002]])
            obj=np.concatenate([.45*(u[:21]-self.fixed[:21])/c.qscale,
                  .3*(v[:21]-self.vel0[:21]*self.u[k])/c.vscale,
                  .32*a[:21]/c.ascale,
                  .30*((wrench-self.fixed[21:].reshape(2,6))/self.wx).ravel(),
                  .24*(ctrl-q[7:36])/c.ctrl_scale,
                  [(u[33]-self.xball[k])/.035,(vb-self.vball[k])/.085,a[35]/1.7]])
            if k==self.n:
                # The final position is fixed to phase zero. Match its velocity
                # and accept the cycle control which takes over at this instant.
                eq[:6]=0.
                eq[19:]=0.
                eq=np.concatenate([eq,(v[:21]-self.terminal[:21])/(c.vscale*.004),[(vb-p.speed)/.001]])
                ctrl=self.u0.copy()
            else:eq=np.concatenate([eq,np.zeros(22)])
            if k==0:
                delta=np.zeros(41)
                mj.mj_differentiatePos(m,delta,self.dt,q,qs[1])
                obj=np.r_[obj,delta[:21]/(c.vscale*.012),delta[35]/.006]
                eq=eq*2.
            else:obj=np.r_[obj,np.zeros(22)]
            if p.knee_min>-.087:
                eq=np.r_[eq,np.minimum(q[[10,16]]-p.knee_min,0.)/.006]
            if self.upper_shell_vertices is not None:
                bc=(q[36:39]-d.xpos[c.torso_body])@d.xmat[c.torso_body].reshape(3,3)
                dv=self.upper_shell_vertices-bc
                nearest=math.sqrt(np.einsum('ij,ij->i',dv,dv).min())-R
                target=self.neck_gap*max(.30,1.-self.u[k]**3)
                eq=np.r_[eq,min(nearest-target,0.)/.00024,max((cp-d.xpos[c.torso_body])@d.xmat[c.torso_body].reshape(3,3)[:,2]-.2865,0.)/.0015]
            if self.hands:
                arm_end=(v[21:35]-self.terminal[21:35])/.08 if k==self.n else np.zeros(14)
                arm_init=delta[21:35]/.04 if k==0 else np.zeros(14)
                eq=np.r_[eq,handerr,arm_end]
                obj=np.r_[obj,arm_init,(q[22:36]-self.angle0[22:36])/.65,v[21:35]/4.,a[21:35]/70.]
            rows.append(np.r_[eq*self.weight,obj])
            if capture:
                saved.append(dict(qpos=q.copy(),qvel=v.copy(),qacc=a.copy(),ctrl=ctrl.copy(),footerr=fpos-self.foot,
                    force=push,root=inv[:6].copy(),clearance=clearance,wrench=wrench.copy(),
                    eq=eq,obj=obj,ang=xgap.min(),cmd=ugap.min(),gap=gap))
        if capture:return {k:np.stack([r[k] for r in saved]) for k in saved[0]}
        return np.stack(rows)

    def f(self,y):return self.evaluate(y).ravel()
    def j(self,y):
        a=self.evaluate(y)
        J=np.zeros(a.shape+(len(y),))
        for z in range(3):
            knots=np.arange(z,self.n,3)
            for j in range(self.nvar):
                idx=knots*self.nvar+j
                h=2e-5
                x=y.copy();x[idx]+=h
                dy=(self.evaluate(x)-a)/h
                for r,col in zip(knots,idx):
                    rows=slice(max(0,r-1),r+2)
                    J[rows,:,col]=dy[rows]
        self.iter+=1
        return J.reshape(-1,len(y))

    def initialize(self):
        # Solve the quiet, two-foot endpoint first. A side facet of the upper
        # back shell otherwise induces a lateral impulse at standstill.
        x=self.pack(self.xgrid)
        def target(z):
            x[:self.nvar]=z
            a=self.evaluate(x,True,first=True)
            loss=np.r_[a['eq'][0],.04*z]
            if self.anchor is not None:
                loss=np.r_[loss,(a['qpos'][0,36]-self.anchor)/.012]
            return loss
        choices=[]
        for seed in (np.zeros(self.nvar),(self.start-self.xgrid[0])/self.scale):
            ans=least_squares(target,seed,max_nfev=35,diff_step=5e-4,method='lm')
            choices.append(ans)
            if np.linalg.norm(ans.fun)<.3:break
        best=min(choices,key=lambda s:s.cost)
        x[:self.nvar]=best.x
        print("stationary fit",round(np.linalg.norm(best.fun),4),flush=True)
        X=self.unpack(x)
        # Hermite positions match the final planted-foot segment of the cycle.
        end=self.s.cubic(self.phase-self.sign*self.dt)[:21]
        end[0]+=(self.phase-self.sign*self.dt)*self.p.speed
        delta=(self.fixed[:21]-end)/self.dt
        t=self.u
        w=t*t*(3.-2.*t)
        X[:,:21]=(1.-w[:,None])*X[0,:21]+w[:,None]*self.fixed[:21]+(t*t*(t-1)*self.T)[:,None]*delta
        X[-2,:21]=end
        X[:,33]=(1-w)*X[0,33]+w*self.xb+(t*t*(t-1)*self.T)*self.p.speed*self.sign
        X[-2,33]=self.xb-self.dt*self.p.speed*self.sign
        if self.hands:
            last=self.s.pose(self.phase-self.sign*self.dt)[22:36]
            arm_delta=(self.angle0[22:36]-last)/self.dt
            X[:,34:48]=(1.-w[:,None])*X[0,34:48]+w[:,None]*self.angle0[22:36]+(t*t*(t-1)*self.T)[:,None]*arm_delta
            X[-2,34:48]=last
        X[:,21:33]=(1.-w[:,None])*X[0,21:33]+w[:,None]*self.fixed[21:33]
        return self.pack(X[:-1])

    def solve(self,maxn=36,weight=1.,y0=None):
        self.weight=weight
        if y0 is None:y0=self.initialize()
        tic=perf_counter()
        r=least_squares(self.f,y0,jac=self.j,method='lm',max_nfev=maxn,xtol=3e-6,ftol=3e-6)
        a=self.evaluate(r.x,True)
        print('bridge',self.sign,self.iter,round(perf_counter()-tic,1),'s',
              'cost',round(np.linalg.norm(a['eq']),2),round(np.linalg.norm(a['obj']),2),
              'peak',round(abs(a['eq']).max(),2),
              'ang',round(a['ang'].min(),3),'cmd',round(a['cmd'][:-1].min(),3),
              'feet mm',round(abs(a['footerr']).max()*1e3,2),flush=True)
        print('speed',a['qvel'][:,35].round(3),'push',a['force'][:,0].round(1),
              'root',np.max(abs(a['root'][:-1]),axis=0).round(2),flush=True)
        return r.x

    def save(self,y,name):
        a=self.evaluate(y,True)
        np.savez_compressed(DYNAMIC/(name+'.npz'),**a,y=y,X=self.unpack(y),n=self.n,sign=self.sign,dt=self.dt,drag=self.drag,phase=self.phase)

    @classmethod
    def load(cls,s,name):
        a=np.load(DYNAMIC/(name+'.npz'))
        b=cls(s,int(a['sign']),int(a['n']),float(a['dt']),float(a['drag']),float(a['phase']) if 'phase' in a else 0.)
        return b,b.pack(a['X'][:-1])

def build_bridge(name,sign=1,n=7,dt=.04,drag=.35,out=None,rounds=((32,.27),(50,1.8))):
    s=Cycle(name)
    b=Bridge(s,sign,n,dt,drag)
    y=None
    for maxn,weight in rounds:
        y=b.solve(maxn,weight,y)
        b.save(y,(out or name)+('_start' if sign>0 else '_stop'))
    return b,y

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--sign",nargs="+",type=int,default=[1,-1])
    ap.add_argument("--n",type=int,default=7)
    ap.add_argument("--drag",type=float,default=.35)
    args=ap.parse_args()
    for name in args.names:
        for sign in args.sign:
            print(name,sign,flush=True)
            build_bridge(name,sign,n=args.n,drag=args.drag)
