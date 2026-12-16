"""Detect any active floor contact inconsistent with its intended upward normal.

A finite box can present a vertical side to a slightly penetrating sole near
an internal joint. The convex upper-envelope version uses only planes. This
check also works on old traces and reports both potential and loaded events.
"""
import argparse,json
import numpy as np
import mujoco as mj
from terrain import OUT,Surface,Grade,Scene,make_ramp,floor_names

def check(name):
    meta=json.loads((OUT/f'{name}.json').read_text(encoding='utf8'))
    cfg=Scene(**meta['scene'])
    surf=Surface(Grade(**meta['grade']))
    m=make_ramp(cfg,surf,tile9=meta['plan'].get('tile9',False))
    d=mj.MjData(m)
    ids={m.geom(g).id:i for i,g in enumerate(floor_names(surf))}
    targets={m.geom(g).id:g for g in ('left_foot','right_foot','ball')}
    record=np.load(OUT/f'{name}.npz')
    q=record['qpos'];v=record['qvel'];u=record['ctrl']
    cf=np.empty(6);events=[];total=0;worst=1.
    for i in range(len(q)):
        d.qpos[:]=q[i]
        mj.mj_fwdPosition(m,d)
        for j,c in enumerate(d.contact):
            a,b=c.geom1,c.geom2
            if a in ids and b in targets:
                k=ids[a];actor=targets[b];sign=1.
            elif b in ids and a in targets:
                k=ids[b];actor=targets[a];sign=-1.
            else:continue
            dot=sign*(surf.normals[k]@c.frame[:3])
            worst=min(worst,dot)
            total+=1
            if dot>=.98:continue
            d.qvel[:]=v[i];d.ctrl[:]=u[i]
            mj.mj_forward(m,d)
            mj.mj_contactForce(m,d,j,cf)
            events.append(dict(frame=i,time_s=i*cfg.dt,actor=actor,surface=k,normal_N=float(cf[0]),
                   alignment=float(dot),penetration_mm=-float(c.dist)*1000))
    loaded=[e for e in events if e['normal_N']>.5]
    out=dict(name=name,geometry=surf.g.kind,frames=len(q),all_ground_contacts=total,
             minimum_axis_dot=float(worst),inconsistent_geometric_contacts=len(events),
             inconsistent_loaded_contacts=len(loaded),
             frames_with_loaded_side_normals=len({e['frame'] for e in loaded}),
             peak_inconsistent_force_N=max((e['normal_N'] for e in loaded),default=0.))
    print(json.dumps(out),flush=True)
    (OUT/f'{name}_seams.json').write_text(json.dumps(dict(**out,events=events),indent=2),encoding='utf8')
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('names',nargs='+')
    for name in p.parse_args().names:check(name)
