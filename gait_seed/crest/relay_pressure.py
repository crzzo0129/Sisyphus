"""Optional one-step, arm-only contact guard.

Predict forward on an isolated copy of the *current* physical state after
the whole-body controller has issued its position targets. If the supporting
hand would lose contact on the very next physics step while the chest and
the other palm are already unloaded, choose the smallest tested arm servo
correction that preserves one loaded contact. Neither the predictor nor the
guard writes to physical qpos, qvel, contact forces or model parameters.
"""
import numpy as np
import mujoco as mj

class PredictPad:
    def __init__(self,runner,cfg):
        self.r=runner;self.c=cfg
        m=runner.m
        self.d=mj.MjData(m)
        self.ball=m.geom('ball').id
        self.chest=m.geom('chest_pad').id
        self.tiles={m.geom(f'{side}_pad_{k}').id:i for i,side in enumerate(('left','right')) for k in range(9)}
        self.site=[m.site(side+'_palm').id for side in ('left','right')]
        self.jac=np.empty((3,m.nv));self.cf=np.zeros(6)
        self.limits=m.jnt_actfrcrange[1:30].copy()*.97
        self.range=m.actuator_ctrlrange
        self.kp=m.actuator_gainprm[:,0]

    def predict(self,u):
        m,d=self.r.m,self.d
        x=self.r.d
        d.time=x.time;d.qpos[:]=x.qpos;d.qvel[:]=x.qvel
        d.ctrl[:]=u;d.qacc_warmstart[:]=x.qacc_warmstart
        mj.mj_forward(m,d)
        mj.mj_step(m,d)
        mj.mj_fwdPosition(m,d)
        closest=1.e3
        for con in d.contact:
            if con.geom1==self.ball:other=con.geom2
            elif con.geom2==self.ball:other=con.geom1
            else:continue
            if other==self.chest or other in self.tiles:closest=min(closest,con.dist)
        return closest

    def apply(self,q,t,u):
        r=self.r;m=r.m;x=r.d
        wt=r.ctl.log['w_hand'];hand=int(np.argmax(wt))
        if wt[hand]<.55:return u
        site=self.site[hand]
        cp=x.site_xpos[site]
        normal=x.qpos[36:39]-cp
        norm=np.linalg.norm(normal)
        if abs(norm-.72)>.007:return u
        arm=slice(15+7*hand,22+7*hand)
        if self.c.preview:
            gap=self.predict(u)
            if gap<-self.c.pad_depth:return u
        else:
            minimum=1.;predicted=1.
            for con in x.contact:
                if con.geom1==self.ball:other=con.geom2;sign=1.
                elif con.geom2==self.ball:other=con.geom1;sign=-1.
                else:continue
                if other==self.chest and con.dist<-.00003:return u
                if other not in self.tiles:continue
                if self.tiles[other]!=hand and con.dist<-.00003:return u
                if self.tiles[other]!=hand:continue
                mj.mj_jac(m,x,self.jac,None,con.pos,m.geom_bodyid[other])
                derivative=sign*con.frame[:3]@(self.jac@x.qvel-x.qvel[35:38])
                minimum=min(minimum,con.dist)
                predicted=min(predicted,con.dist+self.c.gap_time*derivative)
            gap=predicted
            if gap<-self.c.pad_depth or minimum<-.0005:return u
        mj.mj_jacSite(m,x,self.jac,None,site)
        mech=self.jac[:,6:35][:,arm].T@(normal/norm)
        best=u;val=gap
        for load in (self.c.pad_effort if self.c.preview else self.c.pad_effort[:1]):
            z=u.copy()
            torque=self.kp[arm]*(z[arm]-q[arm])+mech*load
            torque=np.clip(torque,self.limits[arm,0],self.limits[arm,1])
            z[arm]=np.clip(q[arm]+torque/self.kp[arm],self.range[arm,0],self.range[arm,1])
            if not self.c.preview:return z
            new=self.predict(z)
            if new<val:best=z;val=new
            if new<-.000003:break
        return best
