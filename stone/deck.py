"""Local feedback for the last double support of a fixed-geometry ascent.

Native MuJoCo supplies the one-substep tangents. Each position target is
held for 10 substeps. Approximate that interval by the local discrete model.
Only angular and velocity errors and the gravity-normal root height matter
after the final step. No effort is made to steer the released sphere.
"""
import os
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
from pathlib import Path
import json,hashlib,argparse
import numpy as np
import mujoco as mj
from .motion import read

def build_gain(m,motion='summit17',start=70.24,eps=1.e-6,end=73.60,tau=1.,quiet=False):
    ref=read(motion)
    q,v,u,loads=[np.asarray(ref[k]) for k in ('q','v','u','loads')]
    first=round(start*50)
    last=min(len(q)-1,round(end*50))
    n=last-first+1
    assert n>10 and m.nu==29 and m.nv==41 and not m.na
    assert m.neq==0 and np.isclose(m.opt.timestep,.002)
    g=-m.opt.gravity/np.linalg.norm(m.opt.gravity)
    d=mj.MjData(m)
    ix=np.r_[0:35,41:76]
    A=np.empty((82,82));B=np.empty((82,29))
    # Q is in tangent coordinates. Position along the flat deck has no target.
    diagonal=np.r_[[0.,0.,0.,175.,175.,22.],[18.,20.,14.,24.,14.,12.]*2,[25.,26.,32.],[3.,3.,3.,3.,2.,2.,2.]*2,
                   [7.,7.,10.,3.,3.,1.],[.12]*12,[.28]*3,[.05]*14]
    assert len(diagonal)==70
    Q=np.diag(diagonal)
    Q[:3,:3]=175.*np.outer(g,g)
    R=np.diag(np.r_[[7.,7.,7.,5.,5.,6.]*2,[9.,7.,8.],[4.,4.,4.,4.,2.,2.,2.]*2])*tau
    K=np.empty((n,29,70))
    P=Q.copy()
    for i in reversed(range(first,last+1)):
        d.qpos[:]=q[i]
        d.qvel[:]=v[i]
        d.ctrl[:]=u[i]
        d.qacc_warmstart[:]=0.
        mj.mj_forward(m,d)
        mj.mjd_transitionFD(m,d,eps,0,A,B,None,None)
        AA=A[ix[:,None],ix]
        BB=B[ix]
        # Arrange zero-order hold in one homogeneous system.
        Z=np.eye(99)
        Z[:70,:70]=AA
        Z[:70,70:]=BB
        rolled=np.linalg.matrix_power(Z,10)
        X,Y=rolled[:70,:70],rolled[:70,70:]
        # Numerical contact Jacobians can spuriously penalize horizontal drift.
        X[:,:3]=(X[:,:3]@g[:,None])*g[None,:]
        X[:3,:3]+=np.eye(3)-np.outer(g,g)
        for _ in range(220 if i==last else 1):
            H=Y.T@P
            L=np.linalg.solve(R+H@Y,H@X)
            tmp=X-Y@L
            P=Q+L.T@R@L+tmp.T@P@tmp
            P=(P+P.T)*.5
        K[i-first]=L
        if not quiet and (i==last or i%50==0):
            print(i/50,'peak gain',round(abs(L).max(),4),'P',round(np.trace(P),4),flush=True)
    assert np.isfinite(K).all()
    return K,first

class Deck:
    def __init__(self,m,path,motion='summit17',start=70.44,blend=.08,gain=1.,clip=.25):
        rec=np.load(path)
        assert str(rec['motion'])==motion
        self.K=rec['K']
        self.first=int(rec['first'])
        self.start=round(start*50)
        self.blend=round(blend*50)
        assert self.first<=self.start
        ref=read(motion)
        self.q,self.v,self.u=[np.asarray(ref[k]) for k in ('q','v','u')]
        self.m=m
        self.dx=np.zeros(41)
        self.scale=gain
        self.clip=clip
    def command(self,k,q,v,actor_command):
        if k<self.start:return actor_command
        alpha=min(1.,(k-self.start+1)/max(self.blend,1))
        j=min(k,len(self.q)-1)
        mj.mj_differentiatePos(self.m,self.dx,1.,self.q[j],q)
        X=np.r_[self.dx[:35],v[:35]-self.v[j,:35]]
        K=self.K[min(j-self.first,len(self.K)-1)]
        adj=np.clip((K@X)*self.scale,-self.clip,self.clip)
        action=self.u[j]-adj
        return np.clip((1.-alpha)*actor_command+alpha*action,*self.m.actuator_ctrlrange.T)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('rollout',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--motion',default='summit17')
    p.add_argument('--start',default=70.24,type=float)
    p.add_argument('--end',default=73.60,type=float)
    p.add_argument('--weight',default=1.,type=float)
    a=p.parse_args()
    from .reintegrate import from_file
    m,data,scene=from_file(a.rollout)
    K,first=build_gain(m,a.motion,a.start,end=a.end,tau=a.weight)
    np.savez_compressed(a.out,K=K,first=first,motion=a.motion,cost=a.weight)
