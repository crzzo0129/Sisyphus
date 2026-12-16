"""Reference-relative leg odometry for the 29-actuator G1 model.

The only live inputs are a root attitude in the initial ramp coordinates, leg
encoders and the previous estimate. A fixed gait supplies planned foot load and
height. Planned support is a hypothesis and slip can accumulate as drift.
"""
import numpy as np
import torch
import mujoco as mj

def quatmat(q):
    w,x,y,z=q.unbind(-1)
    return torch.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
         2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
         2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],-1).reshape(-1,3,3)

class Legs:
    def __init__(self,m,device,dtype=torch.float32):
        ids=m.jnt_bodyid[1:13]
        assert np.all(m.jnt_pos[1:13]==0)
        assert np.all(m.jnt_axis[1:13]==np.eye(3)[[1,0,2,1,1,0]*2])
        r=np.zeros((12,9))
        for i,b in enumerate(ids):mj.mju_quat2Mat(r[i],m.body_quat[b])
        self.tensor=lambda a:torch.as_tensor(a,dtype=dtype,device=device)
        self.fixed=self.tensor(r.reshape(2,6,3,3))
        self.offset=self.tensor(m.body_pos[ids].reshape(2,6,3))
        tips=[]
        for b,side in zip(ids[5::6],['left','right']):
            g=m.geom(side+'_foot')
            assert g.bodyid[0]==b and g.quat[0]==1
            tips.append(g.pos-[0.,0.,g.size[2]])
        self.tips=self.tensor(np.array(tips))
        ax=m.jnt_axis[1:13]
        x,y,z=ax.T
        o=np.zeros_like(x)
        self.cross=self.tensor(np.stack([o,-z,y,z,o,-x,-y,x,o],-1).reshape(2,6,3,3))
        self.outer=self.tensor((ax[:,:,None]*ax[:,None,:]).reshape(2,6,3,3))
        self.perp=self.tensor(np.eye(3))-self.outer

    def fk(self,imu,leg):
        """Sole centers minus the pelvis origin. No world position is accepted."""
        a=leg.reshape(-1,2,6,1,1)
        rot=self.fixed@(self.outer+torch.cos(a)*self.perp+torch.sin(a)*self.cross)
        pos=self.tips[...,None]
        for j in reversed(range(6)):
            pos=self.offset[:,j,:,None]+rot[:,:,j]@pos
        return (quatmat(imu)@pos[...,0].transpose(1,2)).transpose(1,2)

    def offsets(self,q):
        return self.fk(q[:,3:7],q[:,7:19])

class Estimate:
    def __init__(self,env):
        self.leg=Legs(env.m,env.device)
        self.reference=self.leg.offsets(env.refq)
        self.predicted=env.loads[:,3:5].clamp(min=0.)
        self.anchor=None
        if getattr(env.cfg,'lateral_power',0):
            # Weight the leg with higher planned load more strongly in double
            # support. Only the accumulated lateral offset is changed.
            scaled=(self.predicted/125.)**env.cfg.lateral_power
            self.anchor=(scaled+.004)/(scaled.sum(1,keepdims=True)+.008)
        self.error=torch.zeros(env.n,2,3,device=env.device)
        self.delta=torch.zeros(env.n,3,device=env.device)
        self.rate=self.delta.clone()
    def reset(self,mask,q,i):
        self.error=torch.where(mask[:,None,None],self.reference[i]-self.leg.offsets(q),self.error)
        self.delta=torch.where(mask[:,None],0.,self.delta)
        self.rate=torch.where(mask[:,None],0.,self.rate)
    def update(self,q,i,j):
        error=self.reference[j]-self.leg.offsets(q)
        support=torch.minimum(self.predicted[i],self.predicted[j])
        w=(support+0.5)/(support.sum(1,keepdim=True)+1.)
        increment=((error-self.error)*w[:,:,None]).sum(1)
        self.rate=50.*increment
        if self.anchor is not None:
            increment[:,1]=((error-self.error)[:,:,1]*self.anchor[i]).sum(1)
        self.delta=self.delta+increment
        self.delta[:,2]=(error[:,:,2]*w).sum(1)
        self.error=error
