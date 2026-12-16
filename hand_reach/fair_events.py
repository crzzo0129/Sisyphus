"""Inspect failure timing, support loss, measured moment and joint at risk.

Loads are normal impulses. First-pass labels distinguish a failure after a
clean height threshold from a failure en route. Never infer pressure from
the number of geometry pairs alone.
"""
import argparse,json
import numpy as np
import fair_push as F
from fair_summary import write_csv
C=F.C

def events(file,mode,m):
    meta=F.read(file)
    z=meta['branches'][mode]
    with np.load(F.trace(file,mode)) as data:a={k:data[k] for k in C.FIELDS}
    t=a['t'];n=a['N'];x=a['qpos'][:,36:39];v=a['qvel'][:,35:38]
    g=m.opt.gravity;rise=-(x-x[0])@g/np.linalg.norm(g)
    margin=np.minimum(a['qpos'][:,7:36]-m.jnt_range[1:30,0],m.jnt_range[1:30,1]-a['qpos'][:,7:36])
    assert abs(margin.min(axis=1)-a['qmargin']).max()<1.e-8
    names=np.array([m.joint(i+1).name for i in range(29)])
    peak_was=np.maximum.accumulate(x[:,0]);rollback=peak_was-x[:,0]
    early=t<F.GATE+meta['lead_ms']*.001-1.e-9
    above=n[:,:3].sum(axis=1);foot=n[:,3:5].sum(axis=1)
    flags=dict(contact=above<10.,support=foot<10.,ground=n[:,5]<10.,other=n[:,6]>1.e-5,
        rollback=rollback>.020,lateral=abs(x[:,1])>.100,limits=a['qmargin']<-1.e-6)
    if mode=='hands':flags['chest']=n[:,2]>1.e-5
    first={k:int(np.flatnonzero(vv)[0]) for k,vv in flags.items() if vv.any()}
    j=min(first.values(),default=len(t))
    cause=','.join(k for k,vv in first.items() if vv==j) if first else 'none'
    prep=np.flatnonzero(early)
    longest=lambda flag:float(C.longest(flag)*2.)
    row=dict(trial=file.stem,mode=mode,policy=meta['policy'],cap_Nm=meta['cap_Nm'],lead_ms=meta['lead_ms'],
        status=z['status'],cause=cause,first_s=float(t[j]) if first else None,
        first_during_preparation=bool(first and early[j]),t_end=float(t[-1]+F.DT),
        min_joint=names[margin.min(axis=0).argmin()],margin_rad=float(margin.min()),
        first_jnt=names[margin[j].argmin()] if first and cause=='limits' else None,
        closest_unfailed_height_mm=float(1000.*rise[:max(1,j)].max()),
        upper_loss_ms=float((above<10.).sum()*2.),longest_loss_ms=longest(above<10.),
        peak_rollback_mm=float(rollback.max()*1000.),peak_y_mm=float(abs(x[:,1]).max()*1000.),
        pre_height_mm=float(1000.*rise[prep[-1]]) if len(prep) else None,
        pre_speed_mps=float(v[prep[-1],0]) if len(prep) else None,
        pre_close_mm=float(1000.*(x[prep[-1],0]-a['qpos'][prep[-1],0])) if len(prep) else None,
        end_x_speed=float(v[-1,0]),end_y_speed=float(v[-1,1]),tail_vx=z['sustained_vx_mps'],tail_vy=z['sustained_vy_mps'])
    return row

def build(pattern='*'):
    m=C.mj.MjModel.from_xml_path(str(C.ROOT_OUT/(C.DEFAULTS[1]+'.xml')))
    rows=[]
    for file in sorted(F.ROOT.glob(pattern+'_d????_c??.json')):
        for mode in F.read(file)['branches']:
            q=events(file,mode,m);rows.append(q)
            print('%-29s %-6s %-7s %-14s %-28s peak %6.1f mm'%(file.stem,mode,q['status'],q['cause'],q['min_joint'],q['closest_unfailed_height_mm']),flush=True)
    if rows:
        tag='events' if pattern=='*' else 'events_partial'
        write_csv(F.ROOT/(tag+'.csv'),rows)
        F.dump(F.ROOT/(tag+'.json'),rows)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--pattern',default='*')
    build(ap.parse_args().pattern)
