"""One joint-angle load estimate followed by 50 Hz full-state tracking."""
from scene import *
from sphere_contact import contact_model,shoulder_clearance
from load_response import Response
from load_observer import JointObserver,observer_test,regress
from rolling_scan import screen
from cycle_track import residual
import copy

def nominal_plant(base):
    return shoulder_clearance(contact_model(base),[(23,38.3,.29,.09)])

def varied(base,dm,ds):
    if not dm and not ds:return copy.copy(base)
    s=copy.copy(base)
    s.task=replace(base.task,mass=base.task.mass+dm,slope=base.task.slope+ds)
    s.m,s.d,s.geoms=make_turn(s.task,True)
    s.fd=mj.MjData(s.m)
    return s

class Adjustment:
    def __init__(self,observer,response,params=(1.,.67,8.,10.),noise=0.,seed=0):
        self.observer=observer
        self.response=response
        self.params=params
        self.noise=noise
        self.seed=seed
        self.estimate=None
    def __call__(self,angles):
        if self.estimate is not None:raise RuntimeError('One estimate per rollout')
        if self.noise:
            rng=np.random.default_rng(self.seed)
            angles=angles+rng.normal(0.,self.noise*1e-3,angles.shape)
        self.estimate=self.observer.predict(angles)
        return self.response.commands(self.estimate,self.params)

def grid():
    out=[(0.,0.,0.)]
    for j,values in enumerate(((.05,.1,.25,.5,1.),(.025,.05,.1,.25,.5),(.25,.5,1.,2.,4.))):
        for x in values:
            for sign in (-1.,1.):
                p=[0.,0.,0.];p[j]=sign*x
                out.append(tuple(p))
    return out

def brief(s,sv,dy,adjust):
    # Used for tuning only. The reported experiments use screen for every substep.
    m=s.m
    d=s.d=mj.MjData(m)
    d.qpos[:],d.qvel[:]=s.x0;d.qpos[37]+=dy*.001
    start=d.qpos[36]
    peak=start;ret=0.;margin=np.inf
    samples=[];u=s.u
    snap=[]
    for i in range(s.N):
        e=residual(m,d.qpos,d.qvel,s.q[i],s.v[i])
        d.ctrl[:]=np.clip(u[i]+(s.feed[i]-s.K[i]@e),s.low,s.high)
        s.control(i,sv)
        mj.mj_step(m,d,nstep=s.k)
        peak=max(peak,d.qpos[36]);ret=max(ret,peak-d.qpos[36])
        margin=min(margin,np.minimum(d.qpos[7:36]-s.low,s.high-d.qpos[7:36]).min())
        if i<32 and adjust is not None:
            samples.append(d.qpos[7:36].copy())
            if i==31:u=adjust(np.asarray(samples))
        if i+1 in s.cuts:
            A=d.geom_xmat[s.feet].reshape(2,3,3)
            loc=d.geom_xpos[s.feet]-.008*A[:,:,2]
            snap.append(dict(k=i+1,t=(i+1)*s.step,xy=1e3*d.qpos[36:38],feet=1e3*loc[:,:2]))
        if np.linalg.norm(e[:3])>.18 or abs(e[35])>.30:break
    return dict(k=i+1,end=i+1==s.N,duration_s=(i+1)*s.step,qmargin_rad=margin,retreat_mm=ret*1e3,
       progress_mm=(d.qpos[36]-start)*1e3,end_speed_mm_s=np.linalg.norm(d.qvel[35:38])*1e3,snapshots=snap)

def batch(base,sv,observer,response,tag='grid_adapt',conditions=None,enabled=True,full=True,params=(1.,.67,8.,10.),noise=0.):
    outcomes=[]
    for i,(dm,ds,dy) in enumerate(grid() if conditions is None else conditions):
        plant=varied(base,dm,ds)
        adjust=Adjustment(observer,response,params,noise,seed=345+i) if enabled else None
        if full:r=screen(plant,sv,transverse_mm=dy,observer=adjust,check_surface=True)
        else:r=brief(plant,sv,dy,adjust)
        r.update(offsets=[dm,ds,dy],estimated=adjust.estimate if adjust else None,adaptive=enabled,full=full,params=params)
        outcomes.append(r)
        dump(OUT/(tag+'.json'),outcomes)
        print([dm,ds,dy],'est',np.round(r['estimated'],4) if adjust else None,'t',round(r['duration_s'],3),
          'q',round(r['qmargin_rad'],5),'ret',round(r['retreat_mm'],3),'dx',round(r['progress_mm'],3),'speed',round(r['end_speed_mm_s'],3),
          'failures',r.get('failures'),flush=True)
    return outcomes
