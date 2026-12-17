"""Infer mass, incline and transverse offsets from 32 joint-angle readings.

The baseline tracking law uses the full simulated state. Only this extra
observer is limited to joint angles. No ground-truth task value enters the
feedback or the compensator during the evaluated episode.
"""
from scene import *
from cycle_track import residual
import copy

def design():
    rows=[]
    for sign in (-1.,1.):
        for dm,ds,dy in [(.19,0.,0.),(.87,0.,0.),(0.,.073,0.),(0.,.39,0.),
                        (0.,0.,.72),(0.,0.,3.2),(.28,-.048,2.1),(-.12,.088,1.9),
                        (.56,-.20,3.60),(.43,.15,-1.26),(.91,.31,1.45),(.81,-.17,-2.3)]:
            rows.append((dm*sign,ds*sign,dy*sign))
    return np.asarray(rows)

def observe(base,dm=0.,ds=0.,dy=0.):
    # Independent calibration episode under the nominal controller.
    m=base.m
    if dm or ds:
        setup=replace(base.task,mass=base.task.mass+dm,slope=base.task.slope+ds)
        m,_,_=make_turn(setup,True)
    d=mj.MjData(m)
    d.qpos[:],d.qvel[:]=base.x0
    d.qpos[37]+=dy*.001
    samples=np.empty((32,29))
    for i in range(len(samples)):
        err=residual(m,d.qpos,d.qvel,base.q[i],base.v[i])
        d.ctrl[:]=np.clip(base.u[i]+(base.feed[i]-base.K[i]@err),base.low,base.high)
        mj.mj_step(m,d,nstep=base.k)
        samples[i]=d.qpos[7:36]
    return samples

def regress(reference,examples,labels,ridge=.1):
    X=(examples-reference).reshape(len(labels),-1)*1000.
    K=X.T@np.linalg.solve(X@X.T+ridge*np.eye(len(X)),labels)
    return K

class JointObserver:
    def __init__(self,reference,K):
        self.reference=np.asarray(reference)
        self.K=np.asarray(K)
        if self.reference.shape!=(32,29) or self.K.shape!=(32*29,3):raise ValueError('Unexpected matrix dimensions')
    @classmethod
    def calibrate(cls,base,ridge=.1):
        labels=design()
        ref=observe(base)
        examples=np.stack([observe(base,*row) for row in labels])
        return cls(ref,regress(ref,examples,labels,ridge))
    def predict(self,angles):
        series=np.asarray(angles)
        if series.shape!=(32,29):raise ValueError('Supply exactly 32 readings of 29 joint positions')
        return ((series-self.reference).reshape(-1)*1000.)@self.K
    def noise_gains(self):
        # Unit input noise in milliradians. Columns give kg, degrees and mm.
        k=self.K.reshape(32,29,3)
        return dict(iid=np.linalg.norm(self.K,axis=0),constant=np.linalg.norm(k.sum(axis=0),axis=0),
                    iid_equiv=np.linalg.norm(self.K[:,0]+4.7*self.K[:,1]))
    def export(self):
        return dict(reference=self.reference,K=self.K)
def observer_test(base,tag='observer_diagnostic',regs=(.0003,.003,.01,.03,.1,.3,1.,3.,10.)):
    # Validation set for identification only. The motion tests use fresh cases.
    rng=np.random.default_rng(350)
    tests=np.r_[np.array([(x,0.,0.) for x in (-1.,-.5,-.25,0.,.25,.5,1.)]),
                np.array([(0.,x,0.) for x in (-.5,-.25,-.1,-.05,.05,.10,.25,.5)]),
                np.array([(0.,0.,x) for x in (-4.,-2.,-1.,-.5,.5,1.,2.,4.)]),
                rng.uniform(-1.,1.,size=(30,3))*[.94,.39,4.4]]
    reference=observe(base)
    labels=design()
    examples=np.stack([observe(base,*row) for row in labels])
    test_series=np.stack([observe(base,*row) for row in tests])
    np.savez_compressed(OUT/(tag+'.npz'),reference=reference,labels=labels,examples=examples,tests=tests,series=test_series)
    rows=[]
    for ridge in regs:
        K=regress(reference,examples,labels,ridge)
        observer=JointObserver(reference,K)
        values=np.stack([observer.predict(row) for row in test_series])
        error=values-tests
        r=dict(ridge=ridge,mae=np.mean(abs(error),axis=0),q95=np.quantile(abs(error),.95,axis=0),maximum=abs(error).max(axis=0),
                mean_effective_load_error=np.mean(abs(error[:,0]+4.7*error[:,1])),
                transverse_crosstalk=np.max(abs(error[15:23,:2]),axis=0),
                noise_gains=observer.noise_gains(),predictions=values)
        print(ridge,'MAE',np.round(r['mae'],5),'max',np.round(r['maximum'],5),'encoder noise',np.round(r['noise_gains']['iid'],4),
            'equiv',round(r['mean_effective_load_error'],4),flush=True)
        rows.append(r)
    dump(OUT/(tag+'.json'),dict(train=labels,test=tests,rows=rows))
    return rows
