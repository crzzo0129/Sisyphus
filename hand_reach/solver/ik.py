"""Kinematic seeds from simultaneous wrist/foot site targets."""
from scene import *
from scipy.spatial.transform import Rotation
import math

def pose(R):
    return np.roll(R.as_quat(),1)

def palm_layout(ys=.16,z=.66,R=.72):
    p = np.zeros((2,3))
    p[:,1]=[ys,-ys]
    p[:,2]=z-R
    p[:,0]=-np.sqrt(R*R-np.sum(p[:,1:]**2,axis=1))
    normal = -p/R
    y = np.cross([0.,0.,1.],normal)
    y /= np.linalg.norm(y,axis=1,keepdims=True)
    z = np.cross(normal,y)
    return p,np.stack([normal,y,z],axis=-1)

def axis_error(Rd,R):
    E=Rd@R.T
    return .5*np.array([E[2,1]-E[1,2],E[0,2]-E[2,0],E[1,0]-E[0,1]])

class IK:
    def __init__(self,m):
        self.m=m
        self.d=mj.MjData(m)
        self.jp=np.zeros((3,m.nv))
        self.jr=np.zeros_like(self.jp)
        self.qmin=m.jnt_range[1:30,0]+.008
        self.qmax=m.jnt_range[1:30,1]-.008
        self.site_ids=[m.site(side+'_'+kind).id for kind in ['sole','palm'] for side in SIDES]
        self.var_idx=np.r_[0:12,15:29]
        self.sl=[slice(0,6),slice(6,12),slice(15,22),slice(22,29)]
    def solve(self,base,angle,waist,positions,rotations,guess=None,maxiter=40,reg=1e-7):
        m,d=self.m,self.d
        d.qpos[:3]=base
        d.qpos[3:7]=pose(Rotation.from_euler('xyz',[0,angle,0]))
        q=d.qpos[7:36]
        if guess is None:
            q[:] = np.r_[[-.55,0,0,.8,-.45,0]*2,[0,0,waist],[-.9,.45,.1,.5,-.4,.35,-.1],[-.9,-.45,-.1,.5,.4,.35,.1]]
        else:
            q[:]=guess
        q[12:15]=[0.,0.,waist]
        seed=q.copy()
        err=0.
        for k in range(maxiter):
            mj.mj_fwdPosition(m,d)
            err=0.
            for site,ss,goal,Rd in zip(self.site_ids,self.sl,positions,rotations):
                pos=d.site_xpos[site]
                rot=d.site_xmat[site].reshape(3,3)
                dx=goal-pos
                dr=axis_error(Rd,rot)
                r=np.concatenate([dx,.15*dr])
                err+=r@r
                if r@r < 1e-14:continue
                mj.mj_jacSite(m,d,self.jp,self.jr,site)
                J=np.vstack([self.jp[:,6:35][:,ss],.15*self.jr[:,6:35][:,ss]])
                H=J.T@J+(reg+min(.003,2*r@r))*np.eye(J.shape[1])
                g=J.T@r-reg*(q[ss]-seed[ss])
                dq=np.linalg.solve(H,g)
                q[ss]+=np.clip(dq,-.28,.28)
                q[ss]=np.clip(q[ss],self.qmin[ss],self.qmax[ss])
            if err<1e-12:break
        mj.mj_fwdPosition(m,d)
        return d.qpos[:36].copy(),np.sqrt(err)

    def init(self,x=.17,h=.70,ang=.35,waist=.21,bx=1.13,fy=.09,py=.16,pz=.67,
             R=.72,fstance=0.,xpre=.0003,zpre=.0002,bpre=.0003,**kw):
        p,Rot=palm_layout(py,pz,R)
        norm=-p/R
        ball=np.array([x+bx,0,R-bpre])
        p+=ball+norm*xpre
        goals=np.vstack([[fstance,fy,-zpre],[-fstance,-fy,-zpre],p])
        rotations=np.concatenate([np.repeat(np.eye(3)[None],2,axis=0),Rot])
        q,err=self.solve([x,0,h],ang,waist,goals,rotations,**kw)
        self.d.qpos[36:39]=ball
        mj.mj_forward(self.m,self.d)
        return self.d.qpos.copy(),err

def static_report(m,d,cfg,mu=.28):
    """Approximate sliding palm wrench, pitch equilibrium and servo margin."""
    slope=np.deg2rad(cfg.slope)
    mass=m.body_subtreemass[m.body('pelvis').id]
    c=d.subtree_com[m.body('pelvis').id]
    p=d.site('left_palm').xpos
    ctr=d.qpos[36:39]
    n=(ctr-p)/cfg.R
    n=n/np.linalg.norm(n)
    t=np.cross(n,[0.,1.,0.])
    t=t/np.linalg.norm(t)
    push=n-mu*t
    lever=p[2]*push[0]-(p[0]-ctr[0])*push[2]
    scale=cfg.mass*9.81*(np.sin(slope)*cfg.R+np.cos(slope)*cfg.rolling)/(lever+cfg.rolling*push[2])
    P,Q=scale*push[[0,2]]
    cop=(mass*9.81*(np.cos(slope)*c[0]-np.sin(slope)*c[2])-P*p[2]+Q*p[0])/(mass*9.81*np.cos(slope)+Q)
    f=np.array([mass*9.81*np.sin(slope)+P,0,mass*9.81*np.cos(slope)+Q])
    tau=d.qfrc_bias.copy()
    j=np.zeros((3,m.nv))
    for side in SIDES:
        mj.mj_jacSite(m,d,j,None,m.site(side+'_palm').id)
        tau+=j.T@(push*scale*.5)
        push[1]*=-1
        foot=d.site(side+'_sole').xpos.copy()
        foot[0]+=cop
        mj.mj_jac(m,d,j,None,foot,m.body(side+'_ankle_roll_link').id)
        tau-=j.T@(f*.5)
    ctrl=d.qpos[7:36]+tau[6:35]/m.actuator_gainprm[:,0]
    viol=np.abs(ctrl-np.clip(ctrl,*m.actuator_ctrlrange.T))*m.actuator_gainprm[:,0]
    return np.array([*c[[0,2]],P,Q,cop,np.max(viol),tau[10],np.max(np.abs(tau[21:28])),np.max(np.abs(tau[25:28]))])

if __name__=='__main__':
    m=make();ik=IK(m)
    np.set_printoptions(precision=3,suppress=True)
    for x,h,ang,waist,bx,py,pz in [(.2,.715,.2,.25,1.21,.16,.8457),(.2,.69,.35,.2,1.13,.16,.66),(.2,.68,.38,.28,1.11,.16,.54)]:
        q,err=ik.init(x=x,h=h,ang=ang,waist=waist,bx=bx,py=py,pz=pz)
        print('params',x,h,ang,waist,bx,py,pz,'err',err)
        print('left leg',q[7:13],'left arm',q[22:29])
        print('report [cx cz P Q cop ctrl_violation ankle_pitch arm_max wrist_max]')
        print(static_report(m,ik.d,Scene()))
        print(static_report(m,ik.d,Scene(),0))
        for c in ik.d.contact:
            if c.dist<-.002: print(m.geom(c.geom1).name,m.geom(c.geom2).name,c.dist)
