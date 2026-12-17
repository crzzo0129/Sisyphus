"""Run the long 19 degree reference with unseen shoe/terrain friction.

The reference, plant masses, ankle protection, gravity, solver, contact
geometry and controller are the same across trials. Only the tangential
sliding friction in the two feet's explicit terrain pairs is changed.
An independent replay recomputes foot contact velocities in contact frames.
The first-fault screen does not replace the full summit acceptance suite.
"""
from pathlib import Path
import sys, argparse, hashlib, os, json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
import mujoco as mj
CREST=Path(__file__).resolve().parents[1]/'gait_seed'/'crest'
sys.path.insert(0,str(CREST))

def affected(m,surface):
    floor={m.geom(k).id for k in surface.faces}
    feet=[m.geom(k+'_foot').id for k in ('left','right')]
    indices=[]
    for k,(i,j) in enumerate(zip(m.pair_geom1,m.pair_geom2)):
        if i in feet and j in floor or j in feet and i in floor:
            indices.append(k)
    assert len(indices)==2*len(floor)
    assert np.allclose(m.pair_friction[indices,:2],.85,rtol=0.,atol=1e-12)
    return indices,feet,floor

def replay(sim,a,mu,start):
    """Independent integration with the recorded controls and identical friction change."""
    m=sim.m
    d=mj.MjData(m)
    at=round(start/sim.scene.dt)
    q,v,u=a['qpos'],a['qvel'],a['ctrl']
    m.pair_friction[sim.changed,:2]=.85
    idx,feet,floor=affected(m,sim.surface)
    assert idx==sim.changed
    bid=m.geom('ball').id
    d.qpos[:]=q[0]
    d.qvel[:]=v[0]
    d.ctrl[:]=q[0,7:36]
    mj.mj_forward(m,d)
    if np.any(d.qvel):raise ValueError('Not a static start')
    check=np.zeros(2)
    out=np.zeros((len(q),6))
    cf=np.empty(6)
    vel=np.empty((2,6))
    for k in range(len(q)):
        if k==at:m.pair_friction[idx,:2]=mu
        check=np.maximum(check,[abs(q[k]-d.qpos).max(),abs(v[k]-d.qvel).max()])
        d.ctrl[:]=u[k]
        mj.mj_forward(m,d)
        mj.mj_step(m,d)
        # qvel has advanced. Use start-of-step kinematics and the contact
        # force evaluated by mj_step, as in relay_verify.
        for j,g in enumerate(feet):
            mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_GEOM,g,vel[j],0)
        for ci,c in enumerate(d.contact):
            p,r=c.geom
            if p not in floor and r not in floor:continue
            g=r if p in floor else p
            mj.mj_contactForce(m,d,ci,cf)
            if cf[0]<1.e-7:continue
            if g==bid:
                out[k,0]+=cf[0]
            elif g in feet:
                j=feet.index(g)
                w=vel[j]
                x,y,z=c.pos-d.geom_xpos[g]
                speed=w[3:]+[w[1]*z-w[2]*y,w[2]*x-w[0]*z,w[0]*y-w[1]*x]
                tangential=c.frame.reshape(3,3)[1:]@speed
                out[k,1]+=cf[0]
                out[k,2]+=cf[0]*np.linalg.norm(tangential)
                out[k,3]+=np.linalg.norm(cf[1:3])
                out[k,4]+=cf[0]*(np.linalg.norm(cf[1:3])>=.99*c.friction[0]*cf[0])
                if abs(c.friction[0]-(mu if k>=at else .85))>1.e-9:raise ValueError('Wrong pair')
            else:out[k,5]+=cf[0]
    if max(check)>1.e-7:raise ValueError(('Replay mismatch',check))
    return out,check

def summarize(out):
    b,f,s,t,near,bad=out.T
    if not len(b):return None
    return dict(foot_min_N=f.min(),foot_peak_N=f.max(),ball_min_N=b.min(),
        tangential_over_normal=t.sum()/f.sum(),near_cone_load_fraction=near.sum()/f.sum(),
        slip_mm_s=1.e3*s.sum()/f.sum(),unplanned_floor_N=bad.max())

def run(item):
    from tower import setup,integrate
    conf,mu,start,end,save=item
    cfg=json.loads(conf.read_text(encoding='utf8'))
    sim,*_=setup(cfg)
    m=sim.m
    idx,feet,floor=affected(m,sim.surface)
    sim.changed=idx
    ref=m.pair_friction.copy()
    dt=sim.scene.dt
    assert 0.<mu<2. and abs(round(start/dt)*dt-start)<1.e-10 and start<(end or sim.ref.end)
    assert sim.scene.mu_sole==.85 and m.neq==0
    original=sim.action
    if start:
        def act(t):
            # Change coefficients before the solve at this tick, once only.
            if round(t/dt)==round(start/dt):m.pair_friction[idx,:2]=mu
            return original(t)
        sim.action=act
    else:m.pair_friction[idx,:2]=mu
    a,reason,bad=integrate(sim,end=end,quick=True)
    t=a['t'];q=a['qpos']
    if t[-1]>=start:
        ref[idx,:2]=mu
        np.testing.assert_array_equal(ref,m.pair_friction)
    # Validate preintegration start, then compute contact diagnostics.
    out,err=replay(sim,a,mu,start)
    leg=q[:,7:36]
    margin=np.minimum(leg-m.jnt_range[1:30,0],m.jnt_range[1:30,1]-leg)
    effort=np.abs(a['tau'])/m.jnt_actfrcrange[1:30,1]
    drive=a['pad_N'].sum((1,2))+a['chest_N']
    s=sim.surface
    station=np.array([s.project(pt) for pt in q[:,36:39]])
    grade=np.array([s.angle(x) for x in station])
    progress=station-sim.scene.R*grade
    upper=sim.scene.slope+np.rad2deg(grade)
    masks=dict(joint=margin.min(1)<=0.,knee=q[:,[10,16]].min(1)<=.15,
        saturated=effort.max(1)>=1.-1.e-8,contact=a['bad']>=1.e-5,
        weak=(drive<10.)&(upper>=5.),feet=out[:,1]<=10.,ball=out[:,0]<=10.,
        floor=out[:,5]>=1.e-5,rollback=np.maximum.accumulate(progress)-progress>=.02,
        lateral=abs(q[:,37])>=.1)
    events={}
    for key,sel in masks.items():
        w=np.flatnonzero(sel)
        if not len(w):continue
        k=w[0]
        label=None
        if key in ('joint','saturated'):
            j=np.argmin(margin[k]) if key=='joint' else np.argmax(effort[k])
            label=m.joint(1+j).name
        events[key]=[float(t[k]),label,float(upper[k])]
    first=min(events,key=lambda k:events[k][0]) if events else None
    stop=events[first][0] if first else t[-1]+dt
    key=f'mu{round(1.e4*mu):05d}_at{round(start*1000):05d}'
    if save:
        save.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(save/(key+'.npz'),qpos=q,qvel=a['qvel'],ctrl=a['ctrl'],
                            effort=effort,margins=margin,forces=out,t=t,drive=drive,grade_deg=upper)
    return dict(key=key,mu=mu,start_s=start,frames=len(t),duration_s=t[-1]+dt,reason=reason,
            complete=bool(abs(t[-1]+dt-sim.ref.end)<1.e-7 and reason=='complete'),
            first=first,events=events,pre_fault=summarize(out[(t>=start)&(t<stop)]),
            common_clock=summarize(out[(t>=36.252)&(t<44.63)&(t<stop)]),all=summarize(out),
            progress_m=progress[-1]-progress[0],hash=hashlib.sha256(q.tobytes()).hexdigest(),
            replay_error=err.tolist(),pairs=len(idx),expected_mu=.85,controller_hz=1./dt,version=mj.__version__)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--config',type=Path,default=CREST/'tower19x.json')
    p.add_argument('--mu',type=float,nargs='+',default=[.85,.84,.82,.80,.75,.70,.65,.6])
    p.add_argument('--start',type=float,nargs='+',default=[0.])
    p.add_argument('--end',type=float)
    p.add_argument('--save',type=Path)
    p.add_argument('--threads',type=int,default=1)
    a=p.parse_args()
    jobs=list(product([a.config],a.mu,a.start,[a.end],[a.save]))
    a.out.parent.mkdir(exist_ok=True,parents=True)
    with a.out.open('x',encoding='utf8') as f, ProcessPoolExecutor(max_workers=a.threads) as pool:
        for x in pool.map(run,jobs):
            f.write(json.dumps(x)+'\n')
            f.flush()
            print(x['key'],x['reason'],x['duration_s'],x['first'],x['events'].get(x['first']),flush=True)
if __name__=='__main__':main()
