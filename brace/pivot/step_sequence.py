"""
Tracking and foot-placement adjustments using joint targets only.
"""
from turn_control import *
import contextlib,io,copy

def brief(r):
    a=r.rep
    s='t {:.2f} torso {:.1f} ball {} foot {} press {} low {:.4f} sat {:.3f} extra {:.3g}'.format(
        a['duration'],a['torso_deg'][-1],np.round(a['sphere_mm'][:2],1),np.round(a['max_foot_drift_mm'],1),np.round(a['force'],1),
        a['low_load_fraction'],a['saturation_fraction'],sum(a['other_impulses_Ns'].values()))
    return s


@dataclass(frozen=True)
class Servo:
    kz:float=2000.
    kv:float=46.
    kxy:float=240.
    dxy:float=15.
    push:float=10.
    cap:float=35.
    after:float=.22
    before:float=.12
    swing:float=.25
    tilt:float=.0
    ankle:float=.0
    act:float=1.
    velocity:float=.0
    feedback:float=1.

class StepControl(Control):
    def references(self):
        self.fd=mj.MjData(self.m)
        self.F0=np.zeros((self.N,2,3));self.Fv=np.zeros_like(self.F0)
        self.R0=np.zeros((self.N,2,3,3))
        self.jp=np.empty((3,41));self.jr=np.empty((3,41))
        for k in range(self.N):
            self.F0[k],self.Fv[k],self.R0[k],_=self.poses(self.q[k],self.v[k])
        self.land=np.full((self.N,2),100.)
        self.swing=np.zeros_like(self.land)
        for i in range(2):
            swing=self.F0[:,i,2]>.0019
            self.swing[:,i]=swing
            ix=np.flatnonzero((~swing[1:])&swing[:-1])+1
            for u in ix:
                delta=self.tim-self.tim[u]
                self.land[:,i]=np.where(abs(delta)<abs(self.land[:,i]),delta,self.land[:,i])
        return self
    def poses(self,q,v):
        d,m=self.fd,self.m
        d.qpos[:]=q
        mj.mj_fwdPosition(m,d)
        A=d.geom_xmat[self.feet].reshape(2,3,3)
        p=d.geom_xpos[self.feet]-.008*A[:,:,2]
        J=np.empty((2,3,6));V=np.empty((2,3))
        for i,idx in enumerate(self.feet):
            mj.mj_jac(m,d,self.jp,self.jr,p[i],m.geom_bodyid[idx])
            V[i]=self.jp@v
            J[i]=self.jp[:,6+i*6:12+i*6]
        return p,V,A,J
    def control(self,i,c):
        p,v,A,J=self.poses(self.d.qpos,self.d.qvel)
        err=self.F0[i]-p
        dv=self.Fv[i]-v
        par=self.tim[i]
        for j in range(2):
            t=self.land[i,j]
            window=min(1.,max(0.,(c.before+t)/.08),max(0.,(c.after-t)/.08))
            alpha=max(c.swing*self.swing[i,j],window)
            if alpha<=.0001:continue
            force=np.array([c.kxy,c.kxy,c.kz])*err[j]+np.array([c.dxy,c.dxy,c.kv])*dv[j]
            force*=alpha
            force[2]-=window*c.push
            force=np.clip(force,-c.cap,c.cap)
            torque=J[j].T@force
            torque[4:]*=c.ankle
            if c.tilt:
                w=rotvec(self.R0[i,j].T@A[j])
                torque[4]-=alpha*c.tilt*w[1];torque[5]-=alpha*c.tilt*.2*w[0]
            sl=slice(j*6,j*6+6)
            self.d.ctrl[sl]=np.clip(self.d.ctrl[sl]+torque/self.m.actuator_gainprm[sl,0],self.low[sl],self.high[sl])

class Sequence(StepControl):
    def control(self,i,c):
        k=np.searchsorted(self.cuts,i,side='right')
        super().control(i,c[k])
    def trial(self,servos,name=None,show=True):
        rec=Recorder(self)
        def audit(a,i,begin):
            if begin:self.control(i,servos)
            rec(a,i,begin)
        with contextlib.redirect_stdout(io.StringIO()):
            self.run(t=self.N*self.step,audit=audit,feedback=1.,affine=1.,verbose=0)
        z=rec.report(False)
        if show:
            print(name,brief(rec),'legs',np.round(z['foot_deg'][-1],1),'pelvis',np.round(z['pelvis_deg'],1),'qmargin',round(z['min_joint_margin'],3),flush=True)
        if name:
            rec.save(name);dump(OUT/(name+'_landing.json'),dict(cuts=self.cuts,servos=[asdict(c) for c in servos]))
        return rec

def join(seq):
    # State feedback remains active at the splice. No call here advances a plant.
    first=seq[0]; a=copy.copy(first); a.__class__=Sequence
    for b in seq[1:]:
        assert b.task==first.task
    a.cuts=np.cumsum([b.N for b in seq])
    a.N=int(a.cuts[-1]);a.tim=np.arange(a.N)*a.step
    a.q,a.v,a.u=[np.concatenate([getattr(b,k) for b in seq]) for k in ['q','v','u']]
    a.K=np.concatenate([b.K*b.mo.feedback for b in seq])
    a.feed=np.concatenate([b.feed*b.mo.affine for b in seq])
    a.d=mj.MjData(a.m)
    a.references()
    return a
