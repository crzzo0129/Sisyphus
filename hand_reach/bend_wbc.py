"""Curved-surface variant of bridge_wbc.py using the rolling frame from gait_seed.

Add a capsule support at the chest, driven by normal gap and load-share
references. The chest force only occurs in the inverse dynamics QP. No force
is applied in the physics engine except through the native servo commands.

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
N=58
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


from wbc import Gait,Gains,Reference,smooth,window,rotation_from_y
from hybrid_scene import capsule,CHEST_R
CHEST=E[55:58]

class BendController:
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
        self.p=self.ref.plan
        self.o=self.ref.opt
        self.tmin=self.tmin.copy()
        self.tmax=self.tmax.copy()
        self.tmin[15:]*=self.o.arm_ratio
        self.tmax[15:]*=self.o.arm_ratio
        self.chest_id=m.body('torso_link').id
        self.touched=None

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
        cp=self.p
        self.qref[14]=self.ref.waist(t)
        contact,nc,gap=capsule(m,d)
        gc,dgc,gddc=self.ref.gap_sample(t)
        if self.touched is None and gap<cp.trigger:
            self.touched=t
        activation=self.ref.contact(t,self.touched)
        wh=wh*(1.-activation)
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
        if cp.guard_roll:
            w=cp.guard_roll
            idx=np.array([5,11])
            self.le(np.vstack([-E[idx+6],E[idx+6]]),
                np.r_[2*w*dq[idx]+w*w*(q[idx]-m.jnt_range[1+idx,0]-cp.guard_rm),
                     -2*w*dq[idx]+w*w*(m.jnt_range[1+idx,1]-cp.guard_rm-q[idx])])
        if cp.jguard>0:
            w=cp.jguard
            idx=np.array([14,18,25,19,26,20,27,21,28])
            self.le(np.vstack([-E[idx+6],E[idx+6]]),
                np.r_[2*w*dq[idx]+w*w*(q[idx]-m.jnt_range[1+idx,0]-cp.jmargin),
                     -2*w*dq[idx]+w*w*(m.jnt_range[1+idx,1]-cp.jmargin-q[idx])])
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
        w=k.ball_wn
        if k.lateral_ball_wn>0.:
            w=np.array([k.ball_wn,k.lateral_ball_wn])
        tangent,n_ball,an=self.ref.rolling(bvel)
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
        xy_v=tangent@bvel
        dir_xy=xy_v/np.sqrt(xy_v[0]**2+xy_v[1]**2+.005**2)
        drag=roll*dir_xy
        ball_dyn=FB*(cfg.mass*(1+cfg.kappa))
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
                e[:2]*=.05
                e[2]*=.2
            xgoal=a[3][i]+2*w*vt+w*w*e-bias[:3]
            rgoal=w*w*axis_error(self.ref.foot_R[i],R)-2*w*vf[3:]-bias[3:]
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
                # Optional coupled sole-wrench limits adapted from gait_seed.
                # These constrain planned contact, not the simulated geometry.
                if k.mu_diag:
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
        # Linearize the nearest material point on the chest capsule.
        J0,Jd=self.jp,self.jd
        mj.mj_jac(m,d,J0[:3],J0[3:],contact,self.chest_id)
        mj.mj_jacDot(m,d,Jd[:3],Jd[3:],contact,self.chest_id)
        J=J0[:3,:35]
        velocity=J@vel[:35]-bvel
        vgap=nc@velocity
        bias=Jd[:3,:35]@vel[:35]
        curvature=(velocity@velocity-vgap*vgap)/cfg.R
        w=cp.gwn
        target=gddc + 2*w*(dgc-vgap) + w*w*(gc-gap) - nc@bias - curvature + an*(nc@n_ball)
        cost((nc@J@Et - nc@tangent.T@FB)[None,:],np.array([target]),cp.gweight*self.ref.gain(t))
        if cp.cguard and gap<.08:
            w=cp.cguard
            self.le((nc@tangent.T@FB - nc@J@Et)[None,:],
                np.array([nc@bias+curvature-an*(nc@n_ball)+2*w*vgap+w*w*(gap+cp.cpre)]))
        if activation>0.:
            dyn-=J.T@CHEST
            r=(contact-bpos)/cfg.R
            work=(1.+n_ball@r)*tangent-np.outer(tangent@r,n_ball)
            ball_dyn+=work@CHEST+drag[:,None]*(n_ball@CHEST)
            fn=nc@CHEST
            up=n_ball-(n_ball@nc)*nc
            up/=np.linalg.norm(up)
            side=np.cross(up,nc)
            # Uphill rolling has positive near-side material velocity.
            slide=cp.drag*bvel[0]/np.sqrt(cp.vsoft**2+bvel[0]**2)
            aim=nc+up*slide
            target=nom_push*activation/max(.5,-(work[0]@aim+drag[0]*(n_ball@aim)))
            cost(CHEST,aim*target,cp.fweight)
            cost(np.vstack([up-slide*nc,side])@CHEST,np.zeros(2),cp.tweight)
            W=np.vstack([up,side])@CHEST
            lower=target*cp.lower
            upper=max(1.05*lower,cp.upper*activation)
            self.le(np.vstack([W-.18*fn,-W-.18*fn,fn,-fn]),
                    np.array([0,0,0,0,upper,-lower]))
        else:
            self.eq(CHEST,np.zeros(3))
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
                  'gap':gap,'gap_ref':gc,'alpha':activation,'chest_ref':sol[55:58]@nc,
                  'w_foot':wf.copy(),'w_hand':wh.copy(),'base':base.copy(),'bref':ball.copy()}
        return ctrl
