"""Native full-rate measurement screen for transfer policies, with paired seeds.

All cases are integrated from time zero. Path checks at 50 Hz match validate.py.
Support, joint and stop checks use every 2 ms physics step. The examiner sees
the ball for scoring, even when the actor cannot observe it.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import argparse,json,csv
from pathlib import Path
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
import torch
import mujoco as mj
from .engine import Single
from .model import Scene,build
from .task import Task,make_task
from .pressure import label_map
from .quality import longest
from .validate import setup,physical_setup
from .evaluate import policy

class Meter:
    """Map compiled geometry pairs to normal force and tangential load rates."""
    def __init__(self,m,dec):
        assert m.opt.cone==mj.mjtCone.mjCONE_ELLIPTIC
        self.out=np.zeros((1,dec,29),np.float32)
        self.force=torch.from_numpy(self.out)
        names=[m.geom(i).name for i in range(m.ngeom)]
        ball=m.geom('stone').id
        labels=label_map(m)
        lut=np.full((m.ngeom,m.ngeom),29,dtype=np.int32)
        for i,item in enumerate(labels):
            if item!=-1:continue
            for j,key in enumerate(names):
                k=22 if key=='left_foot' else 23 if key=='right_foot' else 28
                lut[i,j]=lut[j,i]=k
        self.expect=lut.copy()
        for j,key in enumerate(names):
            k=labels[j] if labels[j]>=0 else 27
            lut[ball,j]=lut[j,ball]=k
            self.expect[ball,j]=self.expect[j,ball]=30 if k==19 and key!='chest_pad' else k
        self.lut=lut
        self.dec=dec
    def observe(self,d,k,store):
        # The first elliptic constraint row is the normal; check against
        # mj_contactForce via test_meter before using a new MuJoCo build.
        c=d.contact
        valid=c.efc_address>=0
        ids=c.efc_address[valid]
        one,two=c.geom[valid].T
        vals=d.efc_force[ids]
        cats=self.lut[one,two]
        F=np.bincount(cats,weights=vals,minlength=31)
        other=self.expect[one,two]==30
        F[30]=vals[other].sum()
        loaded=(cats<18)|(cats==22)|(cats==23)
        idx=ids[loaded]
        vel=d.efc_vel
        slip=vals[loaded]*np.hypot(vel[idx+1],vel[idx+2])
        where=cats[loaded]
        F[24:27]=np.bincount(np.where(where<18,2,where-22),weights=slip,minlength=3)
        # The recorder's columns 27--30 retain the original ground and
        # collision checks. Only the training gauge exposes impact channels.
        self.out[0,k,:27]=F[:27]
        feet=(where>=22)
        self.out[0,k,27:29]=np.bincount(where[feet]-22,
                weights=vals[loaded][feet]*np.maximum(0.,-vel[idx[feet]]),minlength=2)
        store[:]=F

class Recording(Single):
    def __init__(self,m,dt,n):
        super().__init__(m,dt,False)
        self.gauge=Meter(m,self.dec)
        self.f=np.empty((n*self.dec,31))
        self.u=np.empty((n*self.dec,m.nu))
        self.i=0
        self.qa=np.empty((n*self.dec+1,m.nq))
        self.va=np.empty((n*self.dec+1,m.nv))
    def step(self):
        d=self.d
        if self.target_filter is not None:
            d.ctrl[:]=self.target_filter(round(d.time/.02),d.qpos,d.qvel,d.ctrl)
        for k in range(self.dec):
            i=self.i
            self.qa[i]=d.qpos
            self.va[i]=d.qvel
            mj.mj_step(self.m,d)
            self.u[i]=d.qfrc_actuator[6:35]
            self.gauge.observe(d,k,self.f[i])
            self.i+=1
    def finish(self):
        self.qa[self.i]=self.d.qpos
        self.va[self.i]=self.d.qvel
        return self.qa[:self.i+1],self.va[:self.i+1],self.f[:self.i],self.u[:self.i]

@lru_cache(maxsize=2)
def actor_for(path):
    torch.set_num_threads(1)
    return policy(path)

def dmax(x):return float(np.max(x))
def drop(x,dt):return round(1000.*longest(x<10.,dt),3)

@torch.inference_mode()
def evaluate(args,inspect=None):
    path,slope,mass,branch,seed,n,row,scale,expected,ytol,reverse,velmax,*extra=args
    saved,act=actor_for(path)
    s=replace(Scene(**saved['scene']),slope=slope,mass=mass,dt=.002,collision='shell',
              sole_tau=.006,ball_tau=.016)
    task=replace(Task(**saved['task']),branch=max(0,branch))
    if extra and extra[0]:
        if task.inputs!='robot':raise ValueError('Robot actor required for zero-shot odometry')
        task.inputs='kinematic'
    if len(extra)>=2 and extra[1] is not None:
        if task.inputs!='kinematic':raise ValueError('need kinematic inputs')
        task.lateral_power=int(extra[1])
    if len(extra)>=3 and extra[2] is not None:task.reserve=float(extra[2])
    if s.course and s.course.get("kind")=="arc_crest":raise ValueError("Scheduled release requires the summit auditor")
    if task.mode!='transfer' or (branch and not task.alternate):raise ValueError('Bad task or branch')
    m=build(s)
    e=Recording(m,s.dt,task.horizon)
    p=make_task(e,s,task)
    p.reset_all(True)
    if row:
        dq,dv=physical_setup(n,seed,scale,extra[3] if len(extra)>3 else 'jitter')
        e.d.qpos[:]+=dq[row]
        e.d.qvel[:]+=dv[row]
    supervisor=None
    if task.alternate:
        from .supervise import ShoulderWindow
        supervisor=ShoulderWindow(p)
    for t in range(task.horizon):
        if supervisor:supervisor.observe(p,change=branch==-1)
        reward,end,timeout,_=p.step(act(p.observe()),reset=False)
        if end.item():break
    q,v,f,tau=e.finish()
    if inspect is not None:inspect(m,s,p,q,v,f,tau)
    dt=s.dt
    duration=e.i*dt
    x=q[:,36]-q[0,36]
    y=q[:,37]
    ctl=x[::e.dec]
    rollback=dmax(np.maximum.accumulate(ctl)-ctl)
    done=bool(timeout.item() and t+1==task.horizon)
    peak_y=dmax(np.abs(y[e.dec::e.dec]))
    path_ok=bool(done and x[-1]>=expected and peak_y<=ytol and rollback<=reverse)
    pm=f[:,:18].sum(1)
    torso=f[:,19]
    push=pm+torso
    feet=f[:,22:24].sum(1)
    sphere=f[:,27]
    inc=np.flatnonzero(p.loads[:p.frames,2].cpu().numpy()>10.)
    cut=round((float(inc[0])*.02+.7)/dt) if len(inc) else 0
    window=slice(cut,max(cut,len(tau)-round(1./dt)))
    share=torso[window].sum()/max(1.,push[window].sum())
    peak_other=dmax(f[:,[18,20,21,28,29,30]].sum(1))
    gap=min(float(push.min()),float(feet.min()),float(sphere.min()))
    tail=v[-round(.50/dt):,35:38]
    end_speed=dmax(np.linalg.norm(tail,axis=1))
    jmin=float(np.minimum(q[:,7:36]-m.jnt_range[1:30,0],m.jnt_range[1:30,1]-q[:,7:36]).min())
    use=np.max(abs(tau)/m.jnt_actfrcrange[1:30,1],axis=1)
    chosen=int(p.offset.item()>0)
    decision=supervisor.summary() if supervisor else None
    mode_ok=bool(share>=.50 if not chosen and s.vest else dmax(torso)<2.)
    continuous=bool(gap>=10.)
    passes=bool(path_ok and jmin>=0. and peak_other<1e-3 and continuous and end_speed<=velmax and mode_ok)
    # Jittered trials can deliberately start with an air gap. Preserve the
    # strict score, report first catch and any *subsequent* release separately.
    first=np.flatnonzero(push>=10.)
    catch=int(first[0]) if len(first) else len(push)
    regained=bool(len(first) and catch*dt<=.050+1e-9)
    sustain=float(push[catch:].min()) if len(first) else 0.
    continued=bool(regained and sustain>=10. and feet.min()>=10. and sphere.min()>=10.)
    engaged=bool(path_ok and jmin>=0. and peak_other<1e-3 and continued and end_speed<=velmax and mode_ok)
    shoulder=tau[:,[15,16,17,22,23,24]]
    work=dt*np.maximum(0.,tau*.5*(v[:-1,6:35]+v[1:,6:35])).sum()
    ratio=np.max(f[:,0:18].reshape(-1,2,9),axis=2)
    return dict(policy=Path(path).stem,inputs=task.inputs,branch=branch,id=row,seed=seed,slope=slope,mass=mass,
          first_catch_ms=round(catch*1000.*dt,3) if len(first) else None,post_min_push_N=sustain,
          supported_after_catch=continued,after_catch=engaged,
          longest_relapse_ms=drop(push[catch:],dt) if len(first) else None,
          selected=chosen,shoulder_rms_fraction=decision['max_fraction'] if decision else None,
          seconds=round(duration,4),survived=done,ok=path_ok,supported=continuous,mode_ok=mode_ok,strict=passes,
          x=float(x[-1]),max_y=peak_y,rollback=rollback,peak_y_500hz=dmax(abs(y)),
          reverse_500hz=dmax(np.maximum.accumulate(x)-x),min_gap_rad=jmin,peak_other_N=peak_other,
          end_speed_mps=end_speed,support_floor_N=gap,min_push_N=float(push.min()),min_feet_N=float(feet.min()),
          min_sphere_N=float(sphere.min()),longest_loss_ms=drop(np.minimum(push,np.minimum(feet,sphere)),dt),
          chest_share=share,peak_palm_cell_N=dmax(ratio),effort_peak=dmax(use),sat_ms=float((use>=.9999).sum()*dt*1000.),
          shoulder_peak_Nm=dmax(abs(shoulder)),shoulder_integral=float(dt*np.square(shoulder).sum()),positive_J=float(work),
          sole_slide_mps=float(f[:,24:26].sum()/max(1.,feet.sum())),palm_slide_mps=float(f[:,26].sum()/max(1.,pm.sum())))

def test_meter():
    from .pressure import CpuGauge
    from .test_course import pair
    from .motion import read
    torch.set_num_threads(1)
    sc,cfg=pair('ramp16')
    m=build(replace(sc,collision='shell'))
    d=mj.MjData(m)
    a=CpuGauge(m,10)
    b=Meter(m,10)
    z=read(cfg.motion)
    extra=np.zeros(31)
    errors=[]
    for i in np.linspace(0,len(z['q'])-1,25,dtype=int):
        a.out.fill(0.)
        d.qpos[:]=z['q'][i];d.qvel[:]=z['v'][i];d.ctrl[:]=z['u'][i]
        d.qacc_warmstart[:]=0.
        for k in range(10):
            mj.mj_step(m,d)
            a.sense(m,d,k)
            b.observe(d,k,extra)
        np.testing.assert_allclose(a.out,b.out,rtol=3e-6,atol=1e-4)
        errors.append(float(abs(a.out-b.out).max()))
    print('250 contact samples, maximum difference',max(errors))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('model',nargs='?')
    p.add_argument('out',nargs='?')
    p.add_argument('--slope',type=float,nargs='+',default=[10.5,11.25,12.,12.75,13.5])
    p.add_argument('--mass',type=float,nargs='+',default=[26.,28.,30.,32.,34.])
    p.add_argument('--branch',type=int,nargs='+',choices=[-1,0,1],default=[0])
    for k,v in dict(n=5,seed=39429,rows=0,threads=2,scale=1.,goal=2.6,ylim=.10,rollback=.03,velmax=.03).items():
        p.add_argument('--'+k,default=v,type=type(v))
    p.add_argument('--test',action='store_true')
    p.add_argument('--leg-odometry',action='store_true')
    p.add_argument('--reserve',type=float)
    p.add_argument('--lateral-power',type=int,choices=range(5))
    a=p.parse_args()
    if a.test:return test_meter()
    if a.rows>a.n or a.threads<1:raise ValueError('invalid rows or threads')
    path=Path(a.out)
    path.parent.mkdir(exist_ok=True,parents=True)
    path.with_suffix('.config.json').write_text(json.dumps(vars(a),indent=2))
    jobs=[(a.model,s,w,b,a.seed,a.n,j,a.scale,a.goal,a.ylim,a.rollback,a.velmax,a.leg_odometry,a.lateral_power,a.reserve)
          for s in a.slope for w in a.mass for b in a.branch for j in range(a.rows or a.n)]
    with ProcessPoolExecutor(max_workers=a.threads) as pool,path.with_suffix('.csv').open('w',newline='') as stream:
        out=None;hits=0;passed=0
        for i,row in enumerate(pool.map(evaluate,jobs)):
            if out is None:
                out=csv.DictWriter(stream,fieldnames=list(row))
                out.writeheader()
            out.writerow(row)
            stream.flush()
            hits+=row['ok'];passed+=row['strict']
            if (i+1)%5==0 or i+1==len(jobs):
                print(f'{i+1}/{len(jobs)} path={hits} strict={passed}',flush=True)
if __name__=='__main__':main()
