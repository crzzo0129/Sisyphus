"""Direct collocation of a free-base, rolling-contact chest-brace stride.

The transcription is intentionally separate from the validation simulator.
Ground reactions and chest force appear only in the trajectory search. The
closed-loop validation code uses the original 29 position targets and no
applied forces. Every half stride reflects the legs and body left/right.
"""
from static import *
from scipy.interpolate import CubicSpline
from time import perf_counter
from dataclasses import asdict
from audit import read

DYNAMIC=OUT / "motion"
DYNAMIC.mkdir(exist_ok=True)
IDX=np.r_[0:6,12:18,6:12,18:21,27:33,21:27]
SIGN=np.r_[1,-1,1,-1,1,-1, [1,-1,-1,1,1,-1]*2,-1,-1,1,[1,-1,1,-1,1,-1]*2]
def mirror(rows):
    return rows[...,IDX]*SIGN

def mirror_arms(a):
    return a[...,np.r_[7:14,0:7]]*np.array([1,-1,-1,1,-1,1,-1]*2)

def smooth(u):
    u=np.clip(u,0,1)
    return u**3*(10+u*(-15+6*u))

@dataclass
class Plan:
    angle:float=12.
    mass:float=30.
    n:int=12
    period:float=.36 # time from left to right foot
    speed:float=.14
    double:float=.33 # fraction devoted to double support
    height:float=.018
    width:float=.105 # half stance
    mu:float=.18
    rho:float=.015
    mu_foot:float=.85
    seed:str="chest_0h_14deg_40kg"
    direction:int=1
    wrench_margin:float=0. # blend heuristic wrench limits with a stricter coupled friction margin
    ang_margin:float=.012
    ctrl_margin:float=.022
    arm:list|None=None  # left arm, reflected for right
    contact_limit:float=1.  # torso-local component of active normal along body +Z
    vest:bool=False
    head:bool=False
    head_gap:float=.012
    contact_floor:float=-1.
    pads:bool=False
    contact_geom:str="torso_link"
    arm_path:str=""
    hand_share:float=0.
    knee_min:float=-.10
    sphere_limit:float=10.
    traction_margin:float=.055

def path(plan,u):
    """Foot center targets relative to a translating origin."""
    T=plan.period
    ds=plan.double
    phase=np.clip((u-.5*ds)/(1-ds),0.,1.)
    h=np.sin(np.pi*phase)**2
    prog=smooth(phase)
    shift=plan.speed*T
    left=np.array([(0.5-u)*shift, plan.direction*plan.width,0.])
    right=np.array([(-.5-u+2*prog)*shift,-plan.direction*plan.width,plan.height*h])
    w=.5+.5*smooth(min(u,1-u)/(.5*ds))
    return np.stack([left,right]),np.array([w,1.-w])

class Periodic:
    def __init__(self,plan=Plan()):
        self.plan=plan
        self.n=plan.n
        assert self.n%3==0
        self.dt=plan.period/self.n
        self.case=Case('chest' if plan.direction>0 else 'back',plan.angle,plan.mass,plan.head,plan.vest,plan.pads,plan.contact_geom=='back_guard')
        self.m,self.d,self.geoms=make(self.case,False)
        self.jb=self.m.geom('ball').id
        self.foot=np.array([self.m.geom(i+"_foot").id for i in ["left","right"]])
        self.torso=self.m.geom("chest_pad" if plan.vest else plan.contact_geom).id
        self.torso_body=self.m.geom_bodyid[self.torso]
        self.sole_bodies=self.m.geom_bodyid[self.foot]
        self.nearids=np.array([self.m.geom(k).id for k in ['logo_link','left_shoulder_pitch_link','right_shoulder_pitch_link','left_palm','right_palm']])
        if plan.vest or plan.contact_geom=="logo_link":self.nearids[0]=self.m.geom("torso_link").id
        self.palmids=self.nearids[-2:]
        self.gap_min=np.array([.002,.009,.009,.020,.020])
        self.handids=[]
        if plan.pads:
            self.handids=[self.m.geom(s+"_pad_4").id for s in ("left","right")]
            self.gap_min[-2:]=.011
        if plan.contact_geom=="logo_link":self.gap_min[0]=.00025
        if plan.contact_geom=="back_guard":
            self.nearids=np.r_[self.nearids,self.m.geom('torso_link').id]
            self.gap_min=np.r_[self.gap_min,.008]
        if plan.head:
            self.nearids=np.r_[self.nearids,self.m.geom('head_link').id]
            self.gap_min=np.r_[self.gap_min,plan.head_gap]
        self.jacp=np.zeros((3,self.m.nv))
        self.jacr=self.jacp.copy()
        self.ref=read(OUT/(plan.seed+'.json'))
        self.kp=self.m.actuator_gainprm[:,0]
        self.fric=self.m.dof_frictionloss
        self.tau_max=self.m.jnt_actfrcrange[1:30,1]
        self.lim=self.m.jnt_range[1:30].T
        self.v0=np.zeros(self.m.nv)
        self.nominal=np.zeros(33)
        self.qstate=np.zeros(43)
        self.qstate[:]=self.ref['qpos']
        if plan.arm is not None:
            self.qstate[22:29]=plan.arm
            self.qstate[29:36]=np.asarray(plan.arm)*[1,-1,-1,1,-1,1,-1]
        self.arms=None
        if plan.arm_path:
            self.arms=np.load(DYNAMIC/(plan.arm_path+'.npz'))['arms'].copy()
            assert self.arms.shape==(self.n,14)
            self.qstate[22:36]=self.arms[0]
            values=np.vstack([self.arms,mirror_arms(self.arms),self.arms[:1]])
            self.arm_curve=CubicSpline(np.arange(2*self.n+1)*self.dt,values,bc_type='periodic')
        self.nominal[:3]=self.qstate[:3]
        self.nominal[3:6]=[0.,2*math.atan2(self.qstate[5],self.qstate[3]),0.]
        if plan.direction<0:self.nominal[4]=-2*math.atan2(self.qstate[4],self.qstate[6])
        self.nominal[6:21]=self.qstate[7:22]
        self.initial_x=float(self.qstate[36])
        self.qstate[39:43]=[1,0,0,0]
        self.weight=-self.m.opt.gravity[2]*self.m.body_subtreemass[1]
        self.ref_ground=np.array([-self.m.opt.gravity[0]*(self.m.body_subtreemass[1]+plan.mass)+20.,0.,
                                  self.weight-25.,0.,-.003*self.weight,0.])
        self.nominal[21:27]=self.nominal[27:]=self.ref_ground
        self.fs=np.array([150.,60.,300.,2.,10.,7.])
        self.paths=[path(plan,i/self.n) for i in range(self.n)]
        self.zero=np.zeros(3)
        self.foot_rot=np.array([[plan.direction,0.,0.],[0.,plan.direction,0.],[0.,0.,1.]])
        self.qscale=np.r_[.12,.04,.10,.12,.12,.10,[.28,.17,.17,.45,.28,.09]*2,.18,.16,.19]
        self.vscale=np.r_[.5,.27,.25,.6,.6,.65,[2.,.7,.7,3.,2.2,1.1]*2,.75,.75,.85]
        self.ascale=np.r_[3.,3.5,2.,7.,8.,10.,[65.,16.,16.,80.,50.,22.]*2,20.,18.,20.]
        self.rscale=np.r_[1.0,1.0,1.0,.50,.50,.50]
        self.wforce=np.r_[55.,54.,80.,2.,8.,7.]
        self.ctrl_scale=np.r_[[1.,.9,.95,1.2,.65,.10]*2,.7,.65,.65,np.ones(14)]
        self.dtpos=np.zeros(41)
        self.dtpos[0]=1
        self.dtpos[35]=1
        self.dtpos[39]=1/R
        self.back=plan.direction<0
        self.scales=np.r_[self.qscale,self.fs,self.fs]
        self.eq=1.
        self.track=1.
        self.niter=0
        self.verbose=False

    def seed(self):
        X=np.tile(self.nominal,(self.n,1))
        dt=self.dt
        for k in range(self.n):
            X[k,1]=self.plan.direction*.014*math.sin(np.pi*k/self.n)
            X[k,21+1]=X[k,27+1]=-self.plan.direction*50*math.sin(np.pi*k/self.n)
            X[k,21+4]=X[k,27+4]=8.
        return X,self.initial_x

    def pack(self,X,xb):
        return np.r_[((X-self.nominal)/self.scales).ravel(),(xb-self.initial_x)/.10]
    def unpack(self,y):
        z=y[:-1].reshape(self.n,33)*self.scales+self.nominal
        xb=y[-1]*.10+self.initial_x
        return z,xb

    def states(self,Z,xb,capture=False):
        # Relative x expressed in frame translating at desired speed.
        m,d=self.m,self.d
        N=len(Z)
        poses=np.tile(self.qstate,(N,1))
        poses[:,:3]=Z[:,:3]
        poses[:,7:22]=Z[:,6:21]
        if self.arms is not None:poses[:,22:36]=self.arms
        poses[:,36]=xb
        for k in range(N):
            poses[k,3:7]=quat(Z[k,3],Z[k,4],Z[k,5]+(math.pi if self.back else 0.))
        prev=poses[-1].copy()
        post=poses[0].copy()
        for p,index in ((prev,-1),(post,0)):
            z=mirror(Z[index])
            p[:3]=z[:3]
            p[3:7]=quat(z[3],z[4],z[5]+(math.pi if self.back else 0.))
            p[7:22]=z[6:21]
            if self.arms is not None:p[22:36]=mirror_arms(self.arms[index])
        qs=np.vstack([prev,poses,post])
        delta=np.empty((N+1,m.nv))
        for k in range(N+1):
            mj.mj_differentiatePos(m,delta[k],self.dt,qs[k],qs[k+1])
        vel=(delta[:-1]+delta[1:])*.5+self.plan.speed*self.dtpos
        acc=np.diff(delta,axis=0)/self.dt
        return poses,vel,acc

    def evaluate(self,y,capture=False):
        p,m,d=self.plan,self.m,self.d
        X,xb=self.unpack(y)
        poses,v,a=self.states(X,xb)
        N=len(X)
        result=[];outs=[]
        R0=R
        vc=p.speed
        fsc=self.eq
        g_x=-m.opt.gravity[0];g_z=-m.opt.gravity[2]
        inv=np.zeros(m.nv)
        cf=np.empty(6)
        for k in range(self.n):
            u=X[k]
            target,w=self.paths[k]
            d.qpos[:]=poses[k];d.qvel[:]=v[k]
            mj.mj_fwdPosition(m,d);mj.mj_fwdVelocity(m,d)
            d.qacc[:]=a[k]
            mj.mj_rne(m,d,1,inv)
            inv+=m.dof_armature*a[k]+m.dof_damping*v[k]+self.fric*np.tanh(v[k]/.05)
            gap=mj.mj_geomDistance(m,d,self.torso,self.jb,2.,cf)
            cp=cf[:3]
            rel=cp-poses[k,36:39]
            n=-rel/(R0+gap)
            contact_z=d.xmat[self.torso_body].reshape(3,3)[:,2]@n
            # The torso slides upward relative to a non-slipping rolling sphere's rear face.
            mj.mj_jac(m,d,self.jacp,self.jacr,cp,m.geom_bodyid[self.torso])
            vp=self.jacp@v[k]
            surface=np.array([vc*(1.+rel[2]/R0),0.,-vc*rel[0]/R0])
            slip=surface-vp
            slip-=np.dot(slip,n)*n
            fdir=n-p.mu*slip/np.sqrt(np.dot(slip,slip)+.002**2)
            denom=cp[2]*fdir[0]-(rel[0]-p.rho)*fdir[2]
            herr=[]
            if p.hand_share>0.:
                denom*=1.-p.hand_share
                fdir*=1.-p.hand_share
                applied=self.jacp.T@fdir
                for gid in self.handids:
                    axis=d.geom_xmat[gid].reshape(3,3)[:,0]
                    palm=d.geom_xpos[gid]+.016*axis
                    r=palm-poses[k,36:39]
                    rr=np.linalg.norm(r)
                    hn=-r/rr
                    herr.extend([(rr-R0)/.0013,*((axis-hn)/.035)])
                    mj.mj_jac(m,d,self.jacp,None,palm,m.geom_bodyid[gid])
                    vs=np.array([vc*(1.+r[2]/R0),0.,-vc*r[0]/R0])-self.jacp@v[k]
                    vs-=np.dot(vs,hn)*hn
                    hd=(hn-MU_HAND*vs/np.sqrt(np.dot(vs,vs)+.004**2))*(p.hand_share*.5)
                    fdir+=hd
                    denom+=palm[2]*hd[0]-(r[0]-p.rho)*hd[2]
                    applied+=self.jacp.T@hd
                norm=p.mass*(R0*g_x+p.rho*g_z)/max(denom,.1)
                inv+=applied*norm
                push=fdir*norm
            else:
                norm=p.mass*(R0*g_x+p.rho*g_z)/max(denom,.1)
                push=fdir*norm
                inv+=self.jacp.T@push
            # Ground contacts are generalized forces ONLY during optimization.
            # Rollouts never inject them, not even for stance feet.
            wrench=w[:,None]*u[21:].reshape((2,6))
            fpos=d.geom_xpos[self.foot].copy()
            fmat=d.geom_xmat[self.foot].reshape(2,3,3)
            fpos-=.008*fmat[:,:,2]
            for i,(pt,load) in enumerate(zip(fpos,wrench)):
                mj.mj_jac(m,d,self.jacp,self.jacr,pt,self.sole_bodies[i])
                inv-=self.jacp.T@load[:3]+self.jacr.T@load[3:]
            ctrl=poses[k,7:36]+inv[6:35]/self.kp
            xmargin=np.minimum(poses[k,7:36]-self.lim[0],self.lim[1]-poses[k,7:36])
            cmargin=np.minimum(ctrl-self.lim[0],self.lim[1]-ctrl)
            xy=np.linalg.norm(wrench[:,:2],axis=1)
            fz=wrench[:,2]
            lims=np.array([.018,.078,.031])-p.wrench_margin*np.array([.005,.023,.010])
            wrench_caps=np.maximum(0.,np.abs(wrench[:,3:])-np.maximum(0,fz[:,None])*lims)
            if p.wrench_margin>0.:
                # Necessary bound via Cauchy-Schwarz about CoP. Radius of gyration
                # equals sqrt(a²+b²-COP²) for four pressure corners.
                cx,cy=-wrench[:,4]/np.maximum(fz,1.),wrench[:,3]/np.maximum(fz,1.)
                rz=np.sqrt(np.maximum(.09**2+.03**2-cx**2-cy**2,.03**2))
                yaw=wrench[:,5]-cx*wrench[:,1]+cy*wrench[:,0]
                xy=np.sqrt(xy*xy+p.wrench_margin*(yaw/rz)**2)
            rpy=np.stack([fmat[:,2,1]*p.direction,-fmat[:,2,0]*p.direction,fmat[:,1,0]*p.direction],axis=1)
            fwt=np.where(w>.001,1.,.15)[:,None]
            # Keep frames clear of collisions before transferring to full physics.
            clearance=np.array([mj.mj_geomDistance(m,d,i,self.jb,.20,None) for i in self.nearids])
            eq=np.concatenate([(inv[:6]/self.rscale),
                            [gap/.00045],
                            ((fpos-target)*fwt/[.00065,.00075,.00040]).ravel(),
                            (rpy*fwt/[.006,.008,.023]).ravel(),
                            [push[1]/2.],
                            np.minimum(fz-125.*w,0.)/2.,
                            np.maximum(xy-(p.mu_foot-p.traction_margin)*fz,0.)/2.,
                            (wrench_caps/[.12,.35,.3]).ravel(),
                            np.minimum(xmargin-p.ang_margin,0.)/.005,
                            np.minimum(poses[k,[10,16]]-p.knee_min,0.)/.008,
                            [max(0.,xb-p.sphere_limit)/.004],
                            np.minimum(cmargin-p.ctrl_margin,0.)/.016,
                            np.maximum(np.abs(inv[6:35])/(self.tau_max*.92)-1.,0.)/.02,
                            np.minimum(clearance-self.gap_min,0.)/.001,
                            [max(0.,.45*vc-slip[2])/.01,max(0.,contact_z-p.contact_limit)/.002,
                             max(0.,p.contact_floor-contact_z)/.002],herr])
            hpen=np.array([u[1]-p.direction*.014*math.sin(np.pi*k/self.n),u[3],u[5]])/[.015,.08,.12]
            obj=np.concatenate([.4*(u[:21]-self.nominal[:21])/self.qscale,
                                .2*v[k,:21]/self.vscale,.14*a[k,:21]/self.ascale,
                                .37*((u[21:].reshape(2,6)-self.ref_ground)/self.wforce).ravel(),
                                hpen,.32*(ctrl-poses[k,7:36])/self.ctrl_scale,[.20*(xb-self.initial_x)/.07]])
            result.append(np.concatenate([fsc*eq,obj]))
            if capture:
                outs.append(dict(qpos=poses[k],qvel=v[k],qacc=a[k],ctrl=ctrl,wrench=wrench,forces=push,
                            footing=fpos.copy(),footerr=fpos-target,rpy=rpy,weights=w,gap=gap,slip=slip.copy(),
                            eq=eq,obj=obj,root=inv[:6].copy(),cmargin=cmargin,xmargin=xmargin,clearance=clearance,
                            control=y,active=cp.copy()))
        if capture:
            return {name:np.asarray([i[name] for i in outs]) for name in outs[0]}
        return np.array(result)

    def f(self,y):return self.evaluate(y).reshape(-1)
    def j(self,y):
        y0=self.evaluate(y)
        nrow=self.n
        jac=np.zeros(y0.shape+(len(y),))
        for j in range(3):
            origins=np.arange(j,nrow,3)
            rowsets=[(a, (a+1)%nrow,(a+nrow-1)%nrow) for a in origins]
            for i in range(33):
                yd=y.copy()
                cols=origins*33+i
                h=4e-6
                yd[cols]+=h
                dy=(self.evaluate(yd)-y0)/h
                for r,c in zip(rowsets,cols):
                    jac[list(r),:,c]=dy[list(r)]
        yd=y.copy()
        h=3e-6
        yd[-1]+=h
        jac[:,:,-1]=(self.evaluate(yd)-y0)/h
        if self.verbose and self.niter%10==0:print('iteration',self.niter,'cost',np.linalg.norm(y0),flush=True)
        self.niter+=1
        return jac.reshape(-1,len(y))

    def inspect(self,y):
        a=self.evaluate(y,True)
        print("peak residual",np.max(abs(a['eq'])),"cost EQ",np.linalg.norm(a['eq']),"cost obj",np.linalg.norm(a['obj']),flush=True)
        print("root N/Nm",np.max(abs(a['root']),axis=0).round(2),
              "cmd margin",a['cmargin'].min().round(4),"ang margin",a['xmargin'].min().round(4),flush=True)
        print("foot L(t0),R(t0) pos",a['footing'][0].round(3),'err',np.max(abs(a['footerr']),axis=(0,1)).round(4),
              "angle",np.max(abs(a['rpy']),axis=(0,1)).round(3),flush=True)
        print("push",a['forces'].mean(axis=0).round(3),"std",a['forces'].std(axis=0).round(3),
              "gap mm",np.round(a['gap'].min()*1e3,3),np.round(a['gap'].max()*1e3,3),"min clearance",a['clearance'].min(0).round(3),flush=True)
        print("q0 pelvis/leg",a['qpos'][0,:22].round(3),"ball",a['qpos'][0,36:39].round(3),flush=True)
        return a

    def solve(self,y0,maxn=40,weight=1.,verbose=False):
        self.verbose=verbose;self.eq=weight
        tic=perf_counter()
        result=least_squares(self.f,y0,jac=self.j,method="lm",ftol=2e-6,xtol=2e-6,max_nfev=maxn)
        print("solve",self.niter,"iterations",round(perf_counter()-tic,1),"s",result.message,flush=True)
        self.inspect(result.x)
        return result.x

    def save(self,path,y):
        a=self.evaluate(y,True)
        a.pop('control')
        np.savez_compressed(path,plan=json.dumps(asdict(self.plan)),y=y,**a)

    @classmethod
    def load(cls,path):
        w=np.load(path)
        return cls(Plan(**json.loads(str(w["plan"])))),w["y"]

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--load")
    ap.add_argument("--name",default="period0")
    ap.add_argument("--n",type=int,default=12)
    ap.add_argument("--maxn",type=int,default=40)
    ap.add_argument("--speed",type=float,default=.14)
    ap.add_argument("--weight",type=float,default=.25)
    args=ap.parse_args()
    if args.load:
        c,y=Periodic.load(DYNAMIC/(args.load+'.npz'))
    else:
        c=Periodic(Plan(n=args.n,speed=args.speed));y=c.pack(*c.seed())
    c.inspect(y)
    y=c.solve(y,maxn=args.maxn,weight=args.weight,verbose=True)
    c.save(DYNAMIC/(args.name+'.npz'),y)
