"""Torque-aware whole-body feedback using only position targets on original servos.

Reference trajectories are advisory. The actual state is always integrated by
MuJoCo, including the free ball, both feet and the floating pelvis.
"""
from dataclasses import dataclass
from pathlib import Path
import math, time
from typing import Sequence
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from scipy.optimize import nnls
from scipy.linalg import solve_triangular

from scene import Scene, make, ROOT, OUT, SIDES
from ik import IK, axis_error, palm_layout

E3=np.eye(3)
N=55
E=np.eye(N)
Et=E[:35]
FB=E[53:55]
FEET=(E[35:41],E[41:47])
HANDS=(E[47:50],E[50:53])

def constraints_qp(A,b,C,d,G,g,slack=2e-8):
    """Small equality-constrained least squares with inequality dual QP."""
    H=A.T@A
    j=C.shape[0]
    K=np.zeros((N+j,N+j))
    K[:N,:N]=H
    K[:N,N:]=C.T
    K[N:,:N]=C
    L=np.zeros((N+j,N+1))
    L[:N,:N]=E
    L[:N,N]=A.T@b
    L[N:,N]=d
    ans=np.linalg.solve(K,L)
    x0=ans[:N,N]
    U=g-G@x0
    if U.min()>-1e-7:
        return x0
    P=ans[:N,:N]
    PG=P@G.T
    H2=G@PG
    k=len(U)
    H2.flat[::k+1]+=slack
    lam=np.zeros(k)
    R=np.empty((k,k+7))
    rank=mj.mju_boxQP(lam,R,None,H2,U,np.zeros(k),None)
    if rank<0 or (H2@lam+U).min() < -1e-5:
        # Recover the nonnegative dual directly; boxQP can terminate early
        # on nearly dependent foot torque and center-of-pressure bounds.
        chol=np.linalg.cholesky(.5*(H2+H2.T))
        target=solve_triangular(chol,-U,lower=True,check_finite=False)
        lam=nnls(chol.T,target,maxiter=10*k)[0]
    return x0-PG@lam


@dataclass
class Gait:
    px:float=.23
    pz:float=.707
    ang:float=.35
    waist:float=.27
    bx:float=1.17
    fy:float=.090
    hy:float=.17
    hz:float=.74
    xpre:float=.00022
    zpre:float=.00010
    bpre:float=.00035
    cp:float=-.025
    speed:float=0.
    step_t:float=.38
    double:float=.14
    foot_clear:float=.018
    hand_clear:float=.033
    sway:float=.012
    start:float=.50

@dataclass
class Gains:
    base_xyz:float=2.0
    base_r:float=.7
    torso:float=.42
    swing:float=2.
    foot:float=4.
    foot_r:float=.65
    palm:float=2.
    palm_r:float=.28
    arm_null:float=.012
    posture:float=.006
    ball:float=2.
    f_hand:float=.012
    f_foot:float=.004
    f_foot_z:float=.012
    f_foot_m:float=.04
    f_tangent:float=.06
    f_zmp:float=.010
    robot_wn:float=10.
    body_wn:float=14.
    foot_wn:float=40.
    stance_wn:float=35.
    hand_wn:float=24.
    wrist_wn:float=22.
    ball_wn:float=5.
    joint_wn:float=5.
    mu_foot:float=.7
    yaw_free:float=.032
    friction:float=.09
    slack:float=1e-6
    follow:float=0.
    palm_ff:float=0.
    elbow_yaw:float=0.
    elbow_wn:float=12.
    outwards:float=.25
    yawref:float=.12
    roll_ratio:float=.12
    arm_safe:float=0.
    arm_min:float=.06
    arm_max:float=.7
    sphere_aim:float=0.
    follow_pos:float=0.
    follow_vel:float=0.
    lift_ratio:float=0.
    lateral_ball_wn:float=0.
    lateral_aim:float=0.
    lateral_aim_d:float=0.
    knee_guard:float=0.
    knee_min:float=.10
    ankle_guard:float=0.
    ankle_margin:float=.02
    f_lateral:float=0.
    support_ratio:float=0.
    support_N:float=0.
    ball_y_weight:float=0.
    bias_steer:float=0.
    thrust_steer:float=0.
    mu_diag:float=0.
    yaw_mix:float=0.
    base_yaw:float=0.
    torso_yaw:float=0.
    sole_position:float=.05

def smooth(u):
    return u**3*(10+u*(-15+6*u))

def window(u):
    return np.clip(u,0.,1.)

def rotation_from_y(angle):
    c,s=math.cos(angle),math.sin(angle)
    return np.array([[c,0,s],[0,1.,0],[-s,0,c]])

class Reference:
    def __init__(self,g,cfg):
        self.g=g
        self.cfg=cfg

    def at(self,t):
        g,cfg=self.g,self.cfg
        center=np.array([g.px,0,g.pz])
        pelvisR=rotation_from_y(g.ang)
        ball=np.array([g.px+g.bx,0,cfg.R-g.bpre])
        feet=np.array([[0,g.fy,-g.zpre],[0,-g.fy,-g.zpre]])
        p,Rot=palm_layout(g.hy,g.hz,cfg.R)
        p+=ball+Rot[:,:,0]*g.xpre
        return center,pelvisR,ball,feet,p,Rot,np.array([.5,.5]),np.array([.5,.5])

    def sample(self,t):
        h=.0005
        vals=self.at(t)
        a=self.at(t-h)
        b=self.at(t+h)
        v=[(u-w)*(.5/h) for u,w in zip(b,a)]
        acc=[(u+w-2*z)/(h*h) for u,w,z in zip(b,a,vals)]
        return vals,v,acc

class Controller:
    def __init__(self,m,cfg,gait=None,gains=None,reference=None):
        self.m=m
        self.cfg=cfg
        self.g=gait or Gait()
        self.k=gains or Gains()
        self.ref=reference or Reference(self.g,self.cfg)
        self.ik=IK(m)
        self.pelvis=m.body("pelvis").id
        self.mass=m.body_subtreemass[self.pelvis]
        self.site_foot=[m.site(s+'_sole').id for s in SIDES]
        self.site_hand=[m.site(s+'_palm').id for s in SIDES]
        self.Kp=m.actuator_gainprm[:,0]
        self.tmin=m.jnt_actfrcrange[1:30,0]
        self.tmax=m.jnt_actfrcrange[1:30,1]
        self.umin=m.actuator_ctrlrange[:,0]
        self.umax=m.actuator_ctrlrange[:,1]
        self.massmat=np.empty((m.nv,m.nv))
        self.jp=np.zeros((6,m.nv))
        self.jd=np.zeros_like(self.jp)
        self.C=[]; self.dC=[]; self.A=[]; self.b=[]; self.G=[]; self.gG=[]
        self.zero3=np.zeros(3)
        # Optional model-mismatch tests can use a different physical slope.
        # Replace the actual gravity bias of the robot by the design bias.
        self.grav_bias=None
        if np.linalg.norm(m.opt.gravity-cfg.gravity)>1.e-7:
            self.grav_bias=self.mass*(m.opt.gravity-cfg.gravity)
            self.jc=np.empty((3,m.nv))
        self.log={}

    def init(self):
        m,g,cfg=self.m,self.g,self.cfg
        c,R,b,feet,hands,rot,_,_=self.ref.at(0.)
        goals=np.vstack([feet,hands])
        Rset=np.concatenate([np.repeat(E3[None],2,axis=0),rot])
        q,err=self.ik.solve(c,g.ang,g.waist,goals,Rset)
        self.qref=q[7:36].copy()
        d=mj.MjData(m)
        d.qpos[:36]=q
        d.qpos[36:39]=b
        d.ctrl[:]=self.qref
        mj.mj_forward(m,d)
        self.init_err=err
        return d

    def site(self,d,site):
        m=self.m
        j=self.jp; jd=self.jd
        mj.mj_jacSite(m,d,j[:3],j[3:],site)
        mj.mj_jacDot(m,d,jd[:3],jd[3:],d.site_xpos[site],m.site_bodyid[site])
        J=j[:,:35].copy()
        v=J@d.qvel[:35]
        bias=jd[:,:35]@d.qvel[:35]
        return J,v,bias

    def cost(self,A,b,w):
        self.A.append(A*w)
        self.b.append(np.asarray(b)*w)

    def eq(self,A,b):
        self.C.append(A)
        self.dC.append(b)

    def le(self,G,g):
        self.G.append(G)
        self.gG.append(g)

    def action(self,d,t):
        m,k,g,cfg=self.m,self.k,self.g,self.cfg
        self.A.clear(); self.b.clear(); self.C.clear(); self.dC.clear(); self.G.clear(); self.gG.clear()
        self.log={}
        cost=self.cost
        (base,baseR,ball,feet,palms,palm_R,wf,wh),v,a=self.ref.sample(t)
        pos=d.qpos; vel=d.qvel
        q=pos[7:36]; dq=vel[6:35]
        bpos=pos[36:39]; bvel=vel[35:38]
        # Servo and static torque limits.
        lo=np.maximum(self.tmin,(self.umin-q)*self.Kp)
        hi=np.minimum(self.tmax,(self.umax-q)*self.Kp)
        # Positive damping and dry-friction compensation.
        b=d.qfrc_bias[:35]-d.qfrc_passive[:35]
        if self.grav_bias is not None:
            mj.mj_jacSubtreeCom(m,d,self.jc,self.pelvis)
            b=b+self.jc[:,:35].T@self.grav_bias
        b[6:]+=k.friction*np.tanh(dq/.035)
        mj.mj_fullM(m,d,self.massmat)
        dyn=np.zeros((35,N))
        dyn[:,:35]=self.massmat[:35,:35]
        if k.knee_guard>0:
            # Stay away from the straight-leg singularity near toe-off.
            w=k.knee_guard
            self.le(-E[[9,15]],2*w*dq[[3,9]]+w*w*(q[[3,9]]-k.knee_min))
        if k.ankle_guard>0:
            w=k.ankle_guard
            self.le(-E[[10,16]],2*w*dq[[4,10]]+w*w*(q[[4,10]]-m.jnt_range[5,0]-k.ankle_margin))
        w=k.joint_wn
        reg=-2.*w*dq+w*w*(self.qref-q)
        cost(E[6:35],reg,k.posture)
        cost(E[21:35],reg[15:],k.arm_null)
        if k.elbow_yaw>0:
            # Regularize the redundant arm DoF to avoid elbows passing
            # through the torso. A wrist site alone does not constrain it.
            w=k.elbow_wn
            yaw_j=[17,24]
            rol_j=[16,23]
            cost(E[[23,30]],w*w*(np.array([k.yawref,-k.yawref])-q[yaw_j])-2*w*dq[yaw_j],k.elbow_yaw)
            cost(E[[22,29]],w*w*(np.array([k.outwards,-k.outwards])-q[rol_j])-2*w*dq[rol_j],k.elbow_yaw*k.roll_ratio)
        if k.arm_safe>0:
            # Second-order barrier on shoulder abduction keeps each upper
            # arm clear of the chest through the fast palm return.
            w=k.arm_safe
            S=np.array([1.,-1.])
            u=q[[16,23]]*S
            du=dq[[16,23]]*S
            map_arm=E[[22,29]]*S[:,None]
            self.le(np.vstack([-map_arm,map_arm]),
                    np.r_[2*w*du+w*w*(u-k.arm_min),-2*w*du+w*w*(k.arm_max-u)])
        w=k.robot_wn
        cost(E[:3],a[0]+2*w*(v[0]-vel[:3])+w*w*(base-pos[:3]),k.base_xyz)
        R0=d.xmat[self.pelvis].reshape(3,3)
        w=k.body_wn
        cost(E[3:6],R0.T@(w*w*axis_error(baseR,R0))-2*w*vel[3:6],k.base_r)
        cost(E[18:21],w*w*(self.qref[12:15]-q[12:15])-2*w*dq[12:15],k.torso)
        if k.base_yaw:
            goal=R0.T@(w*w*axis_error(baseR,R0))-2*w*vel[3:6]
            cost(E[5:6],goal[2:3],k.base_yaw)
        if k.torso_yaw:
            cost(E[18:19],w*w*(self.qref[12:13]-q[12:13])-2*w*dq[12:13],k.torso_yaw)
        w=k.ball_wn
        if k.lateral_ball_wn>0.:
            w=np.array([k.ball_wn,k.lateral_ball_wn])
        # Optional tangent basis for a sphere farther up a curved ramp than
        # the feet. The physical geometry and all forward dynamics stay fixed.
        rolling=getattr(self,'rolling_frame',None)
        if rolling is None:
            ball_goal=a[2][:2]+2*w*(v[2][:2]-bvel[:2])+w*w*(ball[:2]-bpos[:2])
        else:
            tangent,n_ball,an=rolling(bpos,bvel)
            ball_goal=tangent@a[2]+2*w*(tangent@(v[2]-bvel))+w*w*(tangent@(ball-bpos))
        if k.bias_steer or k.thrust_steer:
            # A leftward displacement permits more thrust from the left
            # palm. Use load sharing in double support, and bounded variation
            # in total thrust when only one palm is available.
            steer=bpos[1]-ball[1]+.28*(bvel[1]-v[2][1])
            ball_goal[0]+=np.clip(k.thrust_steer*steer,-.45,.45)*(wh[0]-wh[1])
            delt=np.clip(k.bias_steer*steer,-.85,.85)*min(wh[0],wh[1])
            wh=wh+np.array([delt,-delt])
        if k.ball_y_weight>0.:
            cost(FB[:1],ball_goal[:1],k.ball)
            cost(FB[1:],ball_goal[1:],k.ball_y_weight)
        else:
            cost(FB,ball_goal,k.ball)
        gg=cfg.gravity
        roll=cfg.rolling/cfg.R
        xy_v=bvel[:2] if rolling is None else tangent@bvel
        dir_xy=xy_v/np.sqrt(xy_v[0]**2+xy_v[1]**2+.005**2)
        drag=roll*dir_xy
        ball_dyn=FB*(cfg.mass*(1+cfg.kappa))
        ball_rhs=cfg.mass*(gg[:2]+drag*gg[2])
        nom_push=max(0.,-cfg.mass*(gg[0]+drag[0]*gg[2]))
        nom_ground=np.array([-self.mass*gg[0]+nom_push,0.,-self.mass*gg[2]])
        if rolling is not None:
            ball_rhs=cfg.mass*(tangent@gg+drag*(n_ball@gg-an))
            nom_push=max(0.,-ball_rhs[0])
            nom_ground=-self.mass*gg+nom_push*tangent[0]
        for i,fi in enumerate(FEET):
            site=self.site_foot[i]
            p=d.site_xpos[site]; R=d.site_xmat[site].reshape(3,3)
            J,vf,bias=self.site(d,site)
            dyn-=J.T@fi
            active=wf[i]>1e-6
            w=k.stance_wn if active else k.foot_wn
            e=feet[i]-p
            vt=v[3][i]-vf[:3]
            if active:
                # No artificial anchoring. The stance foot position follows
                # measured contact in tangent directions.
                e[:2]*=k.sole_position
                e[2]*=.2
            xgoal=a[3][i]+2*w*vt+w*w*e-bias[:3]
            foot_R=getattr(self,'foot_R',None)
            rgoal=w*w*axis_error(E3 if foot_R is None else foot_R[i],R)-2*w*vf[3:]-bias[3:]
            cost(J[:3]@Et,xgoal,k.foot if active else k.swing)
            cost(J[3:]@Et,rgoal,k.foot_r)
            if active:
                F=nom_ground*wf[i]
                cost(fi[:3],F,k.f_foot)
                cost(fi[2:3],F[2:3],k.f_foot_z)
                cost(fi[3:],np.array([0.,-g.cp*F[2],0.]),k.f_foot_m)
                # Bounds on shear, CoP and yaw torque.
                fz=fi[2]; comps=fi[[0,1,3,4,5]]
                lim=np.array([k.mu_foot,k.mu_foot,.023,.074,k.yaw_free])[:,None]*fz
                self.le(np.vstack([comps-lim,-comps-lim]),np.zeros(10))
                if k.mu_diag:
                    # Additional octagonal bound on total shear prevents an
                    # axiswise friction box from overusing diagonal traction.
                    axy=(fi[0]+fi[1])/math.sqrt(2.)
                    bxy=(fi[0]-fi[1])/math.sqrt(2.)
                    self.le(np.vstack([axy,bxy,-axy,-bxy])-k.mu_diag*fz,np.zeros(4))
                if k.yaw_mix:
                    four=np.vstack([fi[0],fi[1],-fi[0],-fi[1]])-k.mu_foot*fz
                    z=k.yaw_mix*fi[5]
                    self.le(np.vstack([four+z,four-z]),np.zeros(8))
            else:
                self.eq(fi,np.zeros(6))

        for i,hiF in enumerate(HANDS):
            site=self.site_hand[i]
            p=d.site_xpos[site]; R=d.site_xmat[site].reshape(3,3)
            J,vp,bias=self.site(d,site)
            dyn-=J[:3].T@hiF
            r=(p-bpos)/cfg.R
            normal=r/np.linalg.norm(r)
            work=np.array([[1+r[2],0.,-r[0]],[0.,1+r[2],-r[1]]])
            if rolling is None:
                ball_dyn+=work@hiF+drag[:,None]*hiF[2]
            else:
                work=(1.+n_ball@r)*tangent-np.outer(tangent@r,n_ball)
                ball_dyn+=work@hiF+drag[:,None]*(n_ball@hiF)
            active=wh[i]>1e-6
            # Hand point motion relative to the moving sphere.
            w=k.hand_wn
            ep=palms[i]-p
            ev=v[4][i]-vp[:3]
            target=a[4][i]-bias[:3]
            BJ=np.zeros((3,N))
            follow=1. if active else k.follow
            ep+=follow*(bpos-ball)
            ev+=follow*(bvel-v[2])
            if not active:
                ep+=k.follow_pos*(bpos-ball)
                ev+=k.follow_vel*(bvel-v[2])
            if k.lateral_aim or k.lateral_aim_d:
                ep[1]+=k.lateral_aim*(bpos[1]-ball[1])+k.lateral_aim_d*(bvel[1]-v[2][1])
            if rolling is None:
                target[:2]-=follow*a[2][:2]
                BJ[:2]=FB*follow
            else:
                target-=follow*(a[2]-an*n_ball)
                BJ=tangent.T@FB*follow
            if active:
                # Compliant radial force allocation.
                ep-=normal*(.75*(normal@ep))
            cost(J[:3]@Et-BJ,target+2*w*ev+w*w*ep,k.palm)
            w=k.wrist_wn
            rot_err=axis_error(palm_R[i],R)
            if k.sphere_aim:
                rot_err+=k.sphere_aim*np.cross(palm_R[i][:,0],-normal)
            wd=v[5][i]@palm_R[i].T
            ad=a[5][i]@palm_R[i].T
            drff=k.palm_ff*2*w*np.array([wd[2,1],wd[0,2],wd[1,0]])
            drff+=k.palm_ff*.5*np.array([ad[2,1]-ad[1,2],ad[0,2]-ad[2,0],ad[1,0]-ad[0,1]])
            cost(J[3:]@Et,w*w*rot_err-2*w*vp[3:]-bias[3:]+drff,k.palm_r)
            if active:
                fn=normal@hiF
                W=palm_R[i][:,1:].T@hiF
                cost(hiF,normal*(nom_push*wh[i]/max(.50,-normal[0])),k.f_hand)
                if k.f_lateral>0.:
                    cost(W[:1],np.zeros(1),k.f_lateral)
                    cost(W[1:],np.array([-nom_push*wh[i]*k.lift_ratio]),k.f_tangent)
                elif k.lift_ratio:
                    # W is stone-on-hand shear. Raise the stone's near side,
                    # which produces a forward-rolling moment. The on-hand
                    # force is down along the local pad tangent.
                    cost(W,np.array([0.,-nom_push*wh[i]*k.lift_ratio]),k.f_tangent)
                else:
                    cost(W,np.zeros(2),k.f_tangent)
                lim=cfg.mu_palm*.65*fn
                upper=135.*min(1.,3*wh[i]+.05)
                lower=min(upper,k.support_ratio*nom_push*wh[i]/max(.5,-normal[0]))
                if k.support_N>0.:
                    fgoal=np.linalg.norm(normal*(nom_push*wh[i]/max(.50,-normal[0])))
                    lower=min(.95*upper,k.support_N*min(1.,fgoal/67.2))
                self.le(np.vstack([W-lim,-W-lim,fn,-fn]),np.array([0,0,0,0,upper,-lower]))
            else:
                self.eq(hiF,self.zero3)
        self.eq(dyn[:6],-b[:6])
        self.eq(ball_dyn,ball_rhs)
        self.le(np.vstack([dyn[6:],-dyn[6:]]),np.r_[hi-b[6:],b[6:]-lo])
        A=np.vstack(self.A); bl=np.concatenate(self.b)
        C=np.vstack(self.C); de=np.concatenate(self.dC)
        G=np.vstack(self.G); f=np.concatenate(self.gG)
        sol=constraints_qp(A,bl,C,de,G,f,k.slack)
        tau=dyn[6:]@sol+b[6:]
        ctrl=np.clip(q+tau/self.Kp,self.umin,self.umax)
        self.log={'sol':sol,'tau':tau,'ctrl':ctrl,'eq':np.max(abs(C@sol-de)),
                  'viol':np.max(G@sol-f),'err':np.linalg.norm(A@sol-bl),
                  'w_foot':wf.copy(),'w_hand':wh.copy(),'base':base.copy(),'bref':ball.copy()}
        return ctrl
