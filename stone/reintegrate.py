"""Integrate once from the recorded initial state using saved targets only."""
import json
import argparse
from pathlib import Path
import numpy as np
import mujoco as mj

def reintegrate(m, data):
    q,v,u=[data[x] for x in ('qpos','qvel','ctrl')]
    d=mj.MjData(m)
    d.qpos[:]=q[0]
    d.qvel[:]=v[0]
    start=float(q[0,36])
    assert m.nu==29 and (m.actuator_trnid[:,0]==np.arange(1,30)).all()
    assert not any(m.body_mocapid>=0) and m.neq==0
    assert not np.any(d.xfrc_applied) and not np.any(d.qfrc_applied)
    err=np.empty((len(q)-1,2))
    for i,ui in enumerate(u[:len(q)-1]):
        d.ctrl[:]=ui
        mj.mj_step(m,d)
        err[i,0]=np.max(abs(d.qpos-q[i+1]))
        err[i,1]=np.max(abs(d.qvel-v[i+1]))
    first=np.flatnonzero(err[:,0]>1.e-6)
    result=dict(duration=d.time,speed_at_zero=float(abs(v[0]).max()),nctrl=m.nu,
                peak_pos_error=err[:,0].max(),peak_vel_error=err[:,1].max(),
                replay_progress_m=d.qpos[36]-start,recorded_progress_m=q[-1,36]-start,
                first_deviation_s=(first[0]+1)*m.opt.timestep if len(first) else None,
                mj_version=mj.__version__, finite=bool(np.isfinite(err).all()))
    return result

def from_file(name):
    a=np.load(name)
    meta=(json.loads(str(a['meta'])) if 'meta' in a else
          json.loads(Path(name).with_suffix('.json').read_text(encoding='utf8')))
    s=meta['scene']
    if 'mu_sole' in s:
        from gait_seed.scene import make,Scene
        if meta.get('transition'):
            m=mj.MjModel.from_xml_path(str(Path(name).with_suffix('.xml')))
        elif meta.get('grade'):
            from .hill import Grade,Surface
            from gait_seed.terrain import make_ramp
            m=make_ramp(Scene(**s),Surface(Grade(**meta['grade'])),tile9=meta.get('plan',{}).get('tile9',False))
        elif meta.get('pad',{}).get('family')=='tile':
            m=mj.MjModel.from_xml_path(str(Path(name).with_suffix('.xml')))
        else:m=make(Scene(**s))
    else:
        from .model import build,Scene
        if meta.get('grade',{}).get('kind')=='arc_crest':
            m=build(Scene(**s))
        elif meta.get('grade'):
            from .hill import make
            m,_=make(Scene(**s),meta['grade'])
        else:m=build(Scene(**s))
    return m,a,s

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--out')
    ap.add_argument('--audit',action='store_true')
    args=ap.parse_args()
    m,a,sc=from_file(args.name)
    report=reintegrate(m,a)
    print(json.dumps(report,indent=2),flush=True)
    if args.out:
        Path(args.out).parent.mkdir(exist_ok=True,parents=True)
        Path(args.out+'.replay.json').write_text(json.dumps(report,indent=2))
    if args.audit:
        from .audit import audit
        audit(m,a,args.out or 'results/preview',sc["slope"])
