"""Native circular-crest evaluation. No training facets, no release resets.

Run one policy from time zero to the full horizon. Use a 500 Hz screen
before the costlier independent force, geometry and work audit.
"""
from .screen import Meter,Recording,actor_for,setup
from .model import build,Scene
from .push_metrics import release_stats,endpoints,prefix_features
from .hill import profile_for
from .task import make_task,Task
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from itertools import product
from hashlib import sha256
import csv,json,argparse,math
import torch
import numpy as np
import mujoco as mj

class CrestMeter(Meter):
    """Check loaded normals on all terrain, including the ends of boxes."""
    def __init__(self,m,dec,s):
        super().__init__(m,dec)
        self.hull=s.g.top=='circlemesh'
        self.s=s
        kind=mj.mjtGeom.mjGEOM_MESH if self.hull else mj.mjtGeom.mjGEOM_CYLINDER
        k=np.flatnonzero((m.geom_bodyid==0)&(m.geom_type==kind))
        assert len(k)==1
        self.cylinder=int(k[0])
        self.center=s.center
        self.floor={m.geom('left_foot').id:0,m.geom('right_foot').id:1,m.geom('stone').id:2}
        self.max_error=np.zeros(3)
        self.regular=np.zeros(3)
        self.curve=np.zeros(3)
        self.boxes={}
        for gid in range(m.ngeom):
            key=m.geom(gid).name
            if gid==self.cylinder or not (key=='floor' or key.startswith('grade_')):continue
            assert m.geom_type[gid]==mj.mjtGeom.mjGEOM_BOX and m.geom_bodyid[gid]==0
            rot=np.empty(9)
            mj.mju_quat2Mat(rot,m.geom_quat[gid])
            self.boxes[gid]=rot.reshape(3,3)[:,2].copy()
        self.bar=math.cos(math.radians(2.))
        self.ca=-1
        self.first_bad_s=None
        self.worst_shape=-1
        self.worst_N=0.
        self.frames=0
        self.peak=0.
        self.impulse=0.
        self.total=0.
        self.dt=m.opt.timestep
    def observe(self,d,k,store):
        super().observe(d,k,store)
        self.ca+=1
        bad=False
        for c in d.contact:
            if c.efc_address<0:continue
            a,b=c.geom1,c.geom2
            if a in self.floor:obj,ground,sign=a,b,-1.
            elif b in self.floor:obj,ground,sign=b,a,1.
            else:continue
            if ground!=self.cylinder and ground not in self.boxes:continue
            j=self.floor[obj]
            f=d.efc_force[c.efc_address]
            if f<=0.:continue
            curved=ground==self.cylinder
            if not curved:
                cos=sign*(self.boxes[ground]@c.frame[:3])
            elif self.hull:
                from .crest_scene import hull_normal
                cos=sign*(hull_normal(self.s,c.pos)@c.frame[:3])
            else:
                p=c.pos-self.center
                p[1]=0.
                cos=sign*(p@c.frame[:3])/np.linalg.norm(p)
            error=math.degrees(math.acos(min(1.,max(-1.,cos))))
            bucket=self.curve if curved else self.regular
            bucket[j]=max(bucket[j],error)
            if error>self.max_error.max():
                self.worst_shape=ground
                self.worst_N=f
            self.max_error[j]=max(self.max_error[j],error)
            if curved:self.total+=self.dt*f
            if cos<=self.bar:
                if self.first_bad_s is None:self.first_bad_s=self.ca*self.dt
                bad=True
                self.peak=max(f,self.peak)
                self.impulse+=self.dt*f
        if bad:self.frames+=1

def metrics(m,s,q,v,f,tau,dt,done,relay=False):
    tail=round(1./dt)
    n=len(f)
    assert len(q)==len(v)==n+1 and len(tau)==n
    assert m.nu==29 and m.neq==0 and not any(m.body_mocapid>=0)
    assert s.g.top in ('arc','circlemesh') and s.g.high_deg>=s.g.initial_deg>=5.
    a=s.end-s.g.bend*5./s.g.high_deg
    x0,rot=s.frame(a)
    xyz=q[:,36:39]
    slope=(xyz[:-1]-x0)@rot[:,0]<=0.
    station=(xyz-s.last)@s.tangent
    first=np.where(station>=0.)[0]
    ball_on=float(dt*first[0]) if len(first) else None
    path=xyz@s.tangent
    towards=float(np.max(np.maximum.accumulate(path)-path))
    lateral=float(np.max(abs(xyz[:,1])))
    rise=float(-(xyz[-1]-xyz[0])@m.opt.gravity/9.81)
    support=f[:,22:24]
    feet=support.sum(1)
    pad=f[:,:18].reshape(n,2,9).sum(2)
    hands=pad.sum(1)+f[:,19] if relay else pad.max(1)
    loaded=np.flatnonzero(hands>1.)
    letgo=round((1+loaded[-1])*dt,4) if len(loaded) else None
    start=int(loaded[-1])+1 if len(loaded) else n
    after=float(station[-1]-station[start])
    catch=np.flatnonzero(hands>=10.)
    catch=int(catch[0]) if len(catch) else n
    locked=slope.copy()
    locked[:catch]=False
    d=mj.MjData(m)
    ids=np.array([m.geom(k+'_foot').id for k in ('left','right')])
    rear=1.e10
    for pose in q[-tail-1:]:
        d.qpos[:]=pose
        mj.mj_kinematics(m,d)
        for i in ids:
            b=m.geom_bodyid[i]
            r=d.xmat[b].reshape(3,3)
            g=np.empty(9)
            mj.mju_quat2Mat(g,m.geom_quat[i])
            center=d.xpos[b]+r@m.geom_pos[i]
            gap=(center-s.last)@s.tangent-abs(s.tangent@r@g.reshape(3,3))@m.geom_size[i]
            rear=min(rear,gap)
    vtail=v[-tail-1:]
    def vmax(seg):return float(np.linalg.norm(vtail[:,seg],axis=1).max())
    ball=vmax(slice(35,38))
    body=vmax(slice(0,3))
    spin=vmax(slice(38,41))
    joint_min=float(np.minimum(q[:,7:36]-m.jnt_range[1:30,0],m.jnt_range[1:30,1]-q[:,7:36]).min())
    knee=float(q[:,[10,16]].min())
    ratio=abs(tau)/m.jnt_actfrcrange[1:30,1]
    idx=ratio.argmax()
    hit_t,hit_j=np.unravel_index(idx,ratio.shape)
    sat_ms=round(1000.*dt*np.sum(ratio.max(1)>=.9999),3)
    all_other=f[:,[18,20,21,28,29,30] if relay else [18,19,20,21,28,29]].sum(1)
    active=f[:,19]>10.
    chest_s=float(dt*active.sum())
    chest_share=float(f[:,19].sum()/max(1.,hands.sum()))
    chest_task=True
    if relay:
        ix=np.where(active)[0]
        chest_task=False
        if len(ix):
            part=slice(int(ix[0]),int(ix[-1])+1)
            chest_share=float(f[part,19].sum()/max(1.,hands[part].sum()))
            chest_task=bool(chest_s>=4. and chest_share>=.50 and
                       np.max(pad[:ix[0]],initial=0.)>=30. and np.max(pad[ix[-1]+1:],initial=0.)>=30.)
    work=float(dt*np.maximum(tau*.5*(v[:-1,6:35]+v[1:,6:35]),0.).sum())
    stable=bool(done and station[-1]>.72 and rear>.1 and ball<.005 and body<.005 and spin<.015 and
                hands[-tail:].max()<1. and support[-tail:].min()>20.)
    path_ok=bool(stable and chest_task and toward_ok(towards,lateral) and joint_min>0. and knee>.15 and
                all_other.max()<1.e-5 and f[:,27].min()>10. and feet.min()>10.)
    strict=bool(path_ok and slope.any() and hands[slope].min()>=10.)
    engaged=bool(path_ok and locked.any() and hands[locked].min()>=10. and catch*dt<=.05)
    intervals=release_stats(pad.sum(1)+f[:,19],slope,path,dt)
    return dict(seconds=round(n*dt,5),horizon=bool(done),deck_s=ball_on,rise_m=rise,
           beyond_m=float(station[-1]),sole_beyond_m=float(rear),release_s=letgo,coast_m=after,
           rollback_horizontal_m=towards,lateral_m=lateral,min_joint_gap_rad=joint_min,knee_min_rad=knee,
           chest_s=chest_s,chest_share=chest_share,chest_task=chest_task,sole_peak_N=float(feet.max()),
           sole_min_N=float(feet.min()),sole_each_tail_min_N=float(support[-tail:].min()),ball_min_N=float(f[:,27].min()),
           other_peak_N=float(all_other.max()),hand_first_ms=round(catch*dt*1000.,3),
           hand_min_N=float(hands[slope].min()),hand_under10_ms=round(dt*1000.*np.sum((hands<10.)&slope),3),
           hand_tail_peak_N=float(hands[-tail:].max()),sat_ms=sat_ms,peak=float(ratio.max()),
           peak_joint=m.joint(1+int(hit_j)).name,peak_s=float(hit_t*dt),
           ball_mps=ball,body_mps=body,spin_rad_s=spin,work_J=work,
           stable=stable,path=path_ok,loaded=strict,engaged=engaged,clean=bool(strict and not sat_ms),
           checksum=sha256(q[:-1].tobytes()).hexdigest(),**intervals)

def toward_ok(rollback,lateral):
    return rollback<.02 and lateral<.1

@torch.inference_mode()
def trial(item,inspect=None,*,action_hook=None):
    name,mass,resist,seed,reserve,single,branch,gate,*opt=item
    gain,minimum=opt[:2] or (0.,0.)
    hull=opt[2] if len(opt)>2 else 0
    record,net=actor_for(name)
    scene=Scene(**record['scene'])
    cfg=Task(**record['task'])
    if reserve is not None:cfg.reserve=reserve
    if branch and not cfg.alternate:raise ValueError("Need a paired policy")
    cfg.branch=max(0,branch)
    assert scene.course.get('kind')=='arc_crest' and 'warp_training' not in scene.course
    s=profile_for(scene.course)
    test=replace(scene,mass=mass,rolling=.001*resist,dt=.002,collision='shell',sole_tau=.006,ball_tau=.016)
    if len(opt)>3:test=replace(test,shoe_mu=opt[3])
    if single:test=replace(test,course=dict(test.course,single_ccd=True))
    if hull:
        from .crest_scene import hull_course
        test=replace(test,course=hull_course(test.course,hull))
        s=profile_for(test.course)
    m=build(test)
    r=Recording(m,test.dt,cfg.horizon)
    g=r.gauge=CrestMeter(m,r.dec,s)
    p=make_task(r,scene,cfg)
    p.reset_all(True)
    if seed>0:
        dq,dv=setup(2,seed)
        r.d.qpos[:]+=dq[1]
        r.d.qvel[:]+=dv[1]
    assert cfg.horizon==p.frames
    guard=None
    if gain or minimum:
        from .reflex import Reflex
        guard=Reflex(r,test,gain,minimum,cfg.reserve)
        r.target_filter=guard.command
    sup=None
    if cfg.alternate:
        from .supervise import ShoulderWindow
        sup=ShoulderWindow(p,gate)
    for t in range(cfg.horizon):
        if sup:sup.observe(p,change=branch==-1)
        act=net(p.observe())
        if action_hook is not None:act=action_hook(t,act)
        _,stop,end,_=p.step(act,reset=False)
        if stop.item():break
    done=bool(end.item() and t+1==cfg.horizon)
    base=int(p.offset.item())
    relay=test.vest and bool((p.loads[base:base+p.frames,2]>10.).any())
    trace=r.finish()
    if inspect is not None:inspect(m,test,cfg,*trace)
    out=metrics(m,s,*trace,test.dt,done,relay)
    if test.vest and not relay:
        planned=bool(trace[2][:,19].max()<2.)
        for k in ['chest_task','path','loaded','engaged','clean']:
            out[k]=out[k] and planned
    if len(opt)>2:out.update(hull_facets=hull)
    if opt:
        out.update(knee_gain=gain,preview_N=minimum,knee_samples=guard.hits if guard else 0,
                   model_samples=len(guard.fixes) if guard else 0,
                   model_misses=sum(row['after']<10. for row in guard.fixes) if guard else 0)
    decision=sup.summary() if sup else None
    q,v,F,tau=trace
    shoulder=tau[:,[15,16,17,22,23,24]]
    out.update(branch=branch,selected=int(base>0),shoulder_rms=decision['max_fraction'] if decision else None,
               shoulder_peak=float(abs(shoulder).max()),shoulder_total=float((shoulder**2).sum()*test.dt))
    out.update(normal_L=g.max_error[0],normal_R=g.max_error[1],normal_ball=g.max_error[2],
               bad_ms=round(1000.*test.dt*g.frames,3),bad_peak=g.peak,bad_impulse=g.impulse,
               ground_scope='all',straight_peak_deg=g.regular.max(),crown_peak_deg=g.curve.max(),
               first_bad_s=g.first_bad_s,worst_N=g.worst_N,
               worst_ground=m.geom(g.worst_shape).name if g.worst_shape>=0 else None,
               curved_impulse=g.total,pass_normals=bool(g.max_error.max()<2.),
               passed=bool(out['clean'] and g.max_error.max()<2.))
    out.update(endpoints(out))
    out.update(prefix_features(q,v,F,tau,decision,r.dec,test.dt))
    out.update(shoulder_busy_s=float((abs(shoulder).max(1)>=22.5).sum()*test.dt),
               shoulder_p95_Nm=float(np.quantile(abs(shoulder).max(1),.95)),
               mean_sole_slip=float(F[:,24:26].sum()/max(1.,F[:,22:24].sum())))
    return dict(checkpoint=Path(name).stem,steps=record['steps'],motion=cfg.motion,mass=mass,
                rolling_mm=resist,shoe_mu=test.shoe_mu,seed=seed,reserve=cfg.reserve,single=single,**out)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('models',nargs='+')
    p.add_argument('--mass',type=float,nargs='+',default=[29.,30.,31.])
    p.add_argument('--rolling',type=float,nargs='+',default=[13.,15.,17.])
    p.add_argument('--reserve',type=float,nargs='+',default=[None])
    p.add_argument('--seeds',type=int,nargs='+',default=[0])
    p.add_argument('--single',type=int,nargs='+',choices=[0,1],default=[0])
    p.add_argument('--branch',type=int,nargs='+',choices=[-1,0,1],default=[0])
    p.add_argument('--gate',type=float,default=.5)
    p.add_argument('--knee-gain',type=float,nargs='+')
    p.add_argument('--preview-N',type=float,nargs='+')
    p.add_argument('--hull',type=int,nargs='+',help='0 for original cylinder, 64-512 for continuous convex surface')
    p.add_argument('--shoe-mu',type=float,nargs='+')
    p.add_argument('--threads',type=int,default=2)
    o=p.parse_args()
    assert all(z>0. for z in o.mass+o.rolling)
    o.out.parent.mkdir(parents=True,exist_ok=True)
    jobs=list(product(o.models,o.mass,o.rolling,o.seeds,o.reserve,o.single,o.branch,[o.gate]))
    if o.knee_gain or o.preview_N:
        jobs=[base+extra for base in jobs for extra in product(o.knee_gain or [0.],o.preview_N or [0.])]
    if o.hull:
        jobs=[base+((0.,0.) if len(base)==8 else ())+ (facets,) for base in jobs for facets in o.hull]
    if o.shoe_mu:
        assert min(o.shoe_mu)>0. and max(o.shoe_mu)<=2.
        jobs=[base+(0.,)*(11-len(base))+(mu,) for base in jobs for mu in o.shoe_mu]
    meta=dict(cases=jobs,sha256=[sha256(Path(k).read_bytes()).hexdigest() for k in o.models],version=mj.__version__)
    j=o.out.with_suffix('.json')
    if j.exists():assert json.loads(j.read_text())==json.loads(json.dumps(meta))
    else:j.write_text(json.dumps(meta,indent=2))
    print('Native crest evaluation',len(jobs),flush=True)
    out=o.out.with_suffix('.csv')
    with ProcessPoolExecutor(max_workers=o.threads) as pool,out.open('w',newline='') as f:
        for i,z in enumerate(pool.map(trial,jobs)):
            if not i:
                w=csv.DictWriter(f,fieldnames=list(z))
                w.writeheader()
            w.writerow(z)
            f.flush()
            print(i+1,len(jobs),z['checkpoint'],z['seconds'],z['stable'],z['loaded'],z['sat_ms'],z['bad_ms'],z['passed'],flush=True)
if __name__=='__main__':main()
