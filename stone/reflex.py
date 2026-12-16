"""Optional causal safeguards around a 50 Hz actor on the native summit.

The knee correction needs only joint encoders. The trial-step safeguard
uses the native model AND current simulator state. Report the two separately.
Both modify only the position targets held over the next ten physics steps.
"""
import numpy as np
import mujoco as mj
from .hill import profile_for

class Reflex:
    def __init__(self,engine,scene,gain=0.,minimum=0.,reserve=.035):
        self.m=m=engine.m
        self.d=engine.d
        assert m.nu==29 and not engine.cuda and engine.dec==10
        self.gain=float(gain)
        self.minimum=float(minimum)
        assert 0<=gain<=4 and 0<=minimum<=35
        self.kp=m.actuator_gainprm[:,0]
        self.kd=-m.actuator_biasprm[:,2]
        self.bound=m.jnt_actfrcrange[1:30,1]*(1-reserve)
        self.lo,self.hi=m.actuator_ctrlrange.T
        self.hits=0
        self.peak=0.
        self.fixes=[]
        if not minimum:return
        assert m.opt.cone==mj.mjtCone.mjCONE_ELLIPTIC
        self.tmp=mj.MjData(m)
        self.pads=np.array([[m.geom(s+'_pad_'+str(j)).id for j in range(9)] for s in ('left','right')])
        b=m.geom('stone').id
        self.ball=b
        self.ids=np.zeros((m.ngeom,m.ngeom),dtype=np.int8)
        for k,indices in enumerate(self.pads):
            self.ids[indices,b]=self.ids[b,indices]=k+1
        if scene.vest:
            c=m.geom('chest_pad').id
            self.ids[c,b]=self.ids[b,c]=3
        self.vest=scene.vest
        s=profile_for(scene.course)
        self.start,self.rot=s.frame(s.end-s.g.bend*5./s.g.high_deg)
        self.jac=np.zeros((3,m.nv))
    def stats(self):
        return dict(knee_gain=self.gain,knee_samples=self.hits,knee_max_target_rad=self.peak,
                    model_min_N=self.minimum,model_trials=self.fixes)
    def project(self,q,v,c):
        req=self.kp*(c-q[7:36])-self.kd*v[6:35]
        delta=(np.clip(req,-self.bound,self.bound)-req)/self.kp
        return np.clip(c+delta,self.lo,self.hi)
    def predict(self,c):
        tmp=self.tmp
        mj.mj_copyData(tmp,self.m,self.d)
        tmp.ctrl[:]=c
        # Include contact formation at the next policy boundary. Its gap is
        # fixed before that action, whose force is approximated by a hold.
        forces=np.empty((11,3))
        for i in range(11):
            mj.mj_step(self.m,tmp)
            contacts=tmp.contact
            valid=contacts.efc_address>=0
            a,b=contacts.geom[valid].T
            idx=contacts.efc_address[valid]
            vals=tmp.efc_force[idx]
            forces[i]=np.bincount(self.ids[a,b],weights=vals,minlength=4)[1:]
        p=forces.sum(1) if self.vest else forces[:,:2].max(1)
        return p.min(),p.max(),forces,int(np.argmin(p))
    def direction(self,side):
        tmp=self.tmp
        mj.mj_copyData(tmp,self.m,self.d)
        mj.mj_fwdPosition(self.m,tmp)
        k=self.pads[side,4]
        ray=tmp.geom_xpos[self.ball]-tmp.geom_xpos[k]
        ray/=np.linalg.norm(ray)
        mj.mj_jacGeom(self.m,tmp,self.jac,None,k)
        j=15+side*7
        corr=np.zeros(29)
        corr[j:j+4]=(ray@self.jac[:,6+j:6+j+4])/self.kp[j:j+4]
        return corr
    def command(self,t,q,v,base):
        c=base
        if self.gain:
            forecast=q[10:17:6]+.032*v[9:16:6].clip(-2.,0.)
            if forecast.min()<.185:
                c=base.copy()
                c[3:10:6]+=np.clip(self.gain*(.185-forecast),0.,.10)
                c=self.project(q,v,c)
                self.hits+=1
                self.peak=max(self.peak,float(abs(c-base).max()))
        if not self.minimum or (q[36:39]-self.start)@self.rot[:,0]>0:return c
        low,high,f,k=self.predict(c)
        if low>=self.minimum:return c
        side=int(f[:,:2].mean(0).argmax())
        choice=c
        best=low
        action=0
        for which in (side,1-side):
            direction=self.direction(which)
            for newtons in (1,2,4,7,11,16,23,32,-2,-5,-9):
                opt=self.project(q,v,c+direction*newtons)
                nxt,maximum,_,_=self.predict(opt)
                if nxt>best and maximum<=max(190.,high+8.):
                    choice=opt
                    action=newtons
                    side=which
                    best=nxt
                if best>=self.minimum:break
            if best>=self.minimum:break
        self.fixes.append(dict(t=round(t*.02,3),side=side,delta=action,substep=k,
                         before=float(low),after=float(best)))
        return choice
