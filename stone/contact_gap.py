"""Inspect a weak-load sample and vary the step size in a local replay.

Use alongside the continuous replay and crest audit, never in their place.
The shortened comparisons start from recorded q/v and reapply the original
actuator commands. They do not claim full closed-loop robustness.
"""
import json
import argparse
from pathlib import Path
import numpy as np
import mujoco as mj
from .reintegrate import from_file
from .push_metrics import release_stats,runs


def inspect(path,center,pre_steps=(4,14,44,94),divisors=(1,2,4,8,16)):
    path=Path(path)
    m,src,sc=from_file(path)
    d=mj.MjData(m)
    q,v,u=src['qpos'],src['qvel'],src['ctrl']
    audit=np.load(path.with_suffix('.audit.npz'))
    report=json.loads(path.with_suffix('.audit.json').read_text())
    data=np.load(path.parent/'checks'/path.name)
    total=data['pad'].sum((1,2))+audit['chest_N']
    dt=float(m.opt.timestep)
    n=len(total)
    assert dt==report['dt']==.002 and n==len(q)==len(v)==len(u)
    assert max(report['replay_peak'])<1.e-7 and report['unexpected_peak_N']<1.e-6
    load=audit['grade'][:-1]>=5.
    outcome=release_stats(total,load,audit['station']-sc['radius']*np.deg2rad(audit['grade']),dt)
    stone=m.geom('stone').id
    pads={m.geom(f'{s}_pad_{k}').id for s in ('left','right') for k in range(9)}
    if sc['vest']:pads.add(m.geom('chest_pad').id)
    player=set(pads)
    for j in range(m.ngeom):
        if m.geom_bodyid[j] in (0,m.geom_bodyid[stone]):continue
        if m.geom_contype[j] or m.geom_conaffinity[j] or j in m.pair_geom1 or j in m.pair_geom2:
            player.add(j)

    def measure(geoms):
        sep,g=min((mj.mj_geomDistance(m,d,stone,k,.2,None),k) for k in geoms)
        J=np.empty(6)
        counts=0
        push=floor=0.
        for j,c in enumerate(d.contact):
            a,b=c.geom
            if a!=stone and b!=stone:continue
            h=b if a==stone else a
            mj.mj_contactForce(m,d,j,J)
            if m.geom_bodyid[h]==0:floor+=J[0]
            else:
                counts+=1
                push+=J[0]
        return dict(contact_count=counts,nearest=m.geom(g).name,gap_um=sep*1.e6,
                    normal_N=push,floor_N=floor)

    # Geometry is evaluated at the stored pre-step pose. Loads come from
    # the independent continuous replay to preserve solver warm starts.
    def original(i):
        d.qpos[:]=q[i]
        d.qvel[:]=v[i]
        d.ctrl[:]=u[i]
        mj.mj_forward(m,d)
        z=measure(player)
        z.update(index=int(i),time_s=i*dt,normal_N=total[i],floor_N=data['ball_N'][i],
                 grade_deg=audit['grade'][i],speed_mps=np.linalg.norm(v[i,35:38]),
                 left_N=data['pad'][i,0].sum(),right_N=data['pad'][i,1].sum(),chest_N=audit['chest_N'][i])
        return z

    c=round(center/dt)
    a=c-4
    b=c+16
    assert 0<=c-max(pre_steps)<=a and b<=n and load[c]
    points=[original(i) for i in range(a,b)]
    tests=[]
    for pre in pre_steps:
        start=c-pre
        for sub in divisors:
            mj.mj_resetData(m,d)
            m.opt.timestep=dt/sub
            d.qpos[:]=q[start]
            d.qvel[:]=v[start]
            segment=[]
            for j in range(start*sub,b*sub):
                d.ctrl[:]=u[j//sub]
                mj.mj_step(m,d)
                if j>=a*sub:segment.append(dict(time_s=j*m.opt.timestep,**measure(pads)))
            worst=max(segment,key=lambda r:r['gap_um'])
            if sub==1:
                assert max(abs(t['gap_um']-r['gap_um']) for t,r in zip(segment,points))<.01
                assert all(t['contact_count']==r['contact_count'] for t,r in zip(segment,points))
            tests.append(dict(start_s=start*dt,dt_ms=1000.*dt/sub,max_pad_gap_um=worst['gap_um'],
                  nearest_pad=worst['nearest'],at_s=worst['time_s'],min_normal_N=min(t['normal_N'] for t in segment),
                  min_floor_N=min(t['floor_N'] for t in segment),samples=len(segment),
                  without_robot_contacts=sum(t['contact_count']==0 for t in segment)))
    return dict(qhash=report['qhash'],dt=dt,version=mj.__version__,event_s=c*dt,interval=[a*dt,b*dt],
                loaded=outcome,samples=points,local_replays=tests)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('path',type=Path)
    p.add_argument('--center',type=float,required=True)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    r=inspect(a.path,a.center)
    dest=a.out or a.path.with_suffix('.gap.json')
    dest.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    print(dest,r['loaded'])
    print(r['samples'][4])
    print('contacts preserved in',sum(t['without_robot_contacts']==0 for t in r['local_replays']),'of',len(r['local_replays']))
