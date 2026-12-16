"""Extract a measured gait cycle from a logged closed-loop run."""
import json, pathlib,argparse
from scipy.spatial.transform import Rotation
import numpy as np
from scene import Scene, make, OUT
from dataclasses import asdict


def export_case(source="d25",start=10950,n=440,name="seed",cfg=None):
    s=np.load(OUT/(source+".npz"))
    meta=json.loads(str(s['meta'])) if 'meta' in s else {}
    if cfg is None:
        cfg=Scene(**meta['scene']) if meta else Scene(self_collision=source=='clean_try')
    m=make(cfg)
    i=start; j=i+n; stride=round(.02/cfg.dt)
    assert n%stride==0 and j<len(s['t'])
    info={
        "source": source, "frame_start":i, "frame_end_exclusive":j,
        "source_time_start":float(s['t'][i]), "period_s":n*cfg.dt,
        "dt_s":cfg.dt,"scene":asdict(cfg),
        "axes": "+x uphill, +z normal from ramp, +y left. Gravity is rotated. SI; quaternions wxyz.",
        "gait": meta.get("gait",{}),"gains":meta.get("gains",{}),
        "F": "ground on feet then stone on hands, [left foot, right foot, left palm, right palm] in global ramp axes",
        "phase": "0=double support leading to left stance, 0.5=double support leading to right stance",
        "dof_map": [m.joint(k+1).name for k in range(29)],
        "actuator_joint_id": m.actuator_trnid[:,0].tolist(),
        "qpos": "pelvis xyz(0:3) + wxyz(3:7), 29 hinges (7:36), sphere xyz(36:39) + wxyz(39:43)",
        "qvel": "pelvis world linear(0:3), local angular(3:6), hinge rates (6:35), sphere world linear (35:38), local angular (38:41)",
        "actuators": [m.actuator(k).name for k in range(m.nu)],
        "kp": m.actuator_gainprm[:,0].tolist(),
        "ctrlrange":m.actuator_ctrlrange.tolist(),
        "forward_increment_m":float(s['qpos'][j,36]-s['qpos'][i,36]),
        "hinge_end_error_norm_rad":float(np.linalg.norm(s['qpos'][j,7:36]-s['qpos'][i,7:36])),
        "hinge_rate_end_error_norm_rad_s":float(np.linalg.norm(s['qvel'][j,6:35]-s['qvel'][i,6:35])),
        "note":"Sphere motion and pelvis translation are not periodic. Align root x per phase observation. Measured controls require state feedback, do not treat as a stable open-loop policy."
    }
    pack={key:s[key][i:j].copy() for key in ('qpos','qvel','ctrl','w_foot','w_hand','F','M','act','bref','base')}
    x_ref=pack['qpos'][0,0].copy()
    pack['qpos'][:,[0,36]]-=x_ref
    pack['base'][:,0]-=x_ref;pack['bref'][:,0]-=x_ref
    pack['t']=np.arange(n)*cfg.dt
    pack['phase']=np.arange(n)/n
    pack['qpos_end']=s['qpos'][j].copy();pack['qpos_end'][[0,36]]-=x_ref
    pack['qvel_end']=s['qvel'][j].copy()
    pack['ctrl_mean_50hz']=pack['ctrl'].reshape(n//stride,stride,29).mean(axis=1)
    pack['qpos_50hz']=pack['qpos'][::stride]
    pack['qvel_50hz']=pack['qvel'][::stride]
    pack['phase_50hz']=pack['phase'][::stride]
    pack['F_mean_50hz']=pack['F'].reshape(n//stride,stride,4,3).mean(axis=1)
    if 'pad_N' in s:
        pack['pad_N']=s['pad_N'][i:j]
        pack['pad_N_mean_50hz']=pack['pad_N'].reshape(n//stride,stride,2,7).mean(axis=1)
    for key in ['w_hand','w_foot','base','bref']:
        pack[key+'_50hz']=pack[key][::stride]
    quat=pack['qpos'][:,39:43]
    pack['omega_sphere_world']=Rotation.from_quat(np.roll(quat,-1,axis=1)).apply(pack['qvel'][:,38:41])
    pack['omega_sphere_world_50hz']=pack['omega_sphere_world'][::stride]
    info['root_increment_m']=float(pack['qpos_end'][0]-pack['qpos'][0,0])
    info['root_x_offset_source_m']=float(x_ref)
    info['time_50hz_note']='Local reset state at t=0,20,...ms; controls and force are arithmetic means over following 10 substeps.'
    pack['meta']=json.dumps(info)
    np.savez_compressed(OUT/f"{name}_cycle.npz",**pack)
    (OUT/f"{name}_cycle.json").write_text(json.dumps(info,indent=2),encoding='utf8')
    print(name,info['forward_increment_m'],info['hinge_end_error_norm_rad'],info['hinge_rate_end_error_norm_rad_s'])

def choose_cycle(source,min_cycle=4):
    s=dict(np.load(OUT/(source+".npz")))
    meta=json.loads(str(s['meta']))
    cfg=meta['scene'];g=meta['gait']
    start=round((g['start']+.5*g['ramp'])/cfg['dt'])
    n=round(2*g['step_t']/cfg['dt'])
    q=s['qpos'];v=s['qvel']
    end=len(q)-n
    if g.get('stop_cycle',0):
        end=min(end,start+(g['stop_cycle']-1)*n)
    candidates=[]
    for i in range(start+min_cycle*n,end,n):
        j=i+n
        dp=np.linalg.norm(q[i,7:36]-q[j,7:36])
        dv=np.linalg.norm(v[i,6:35]-v[j,6:35])
        dr=np.linalg.norm(q[i,1:7]-q[j,1:7])
        db=np.linalg.norm(q[i,37:39]-q[j,37:39])
        score=dp+.08*dv+dr*4+db*5
        candidates.append((score,i))
    if not candidates:raise ValueError('No complete cycle available.')
    return min(candidates)[1],n

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('source')
    p.add_argument('name')
    p.add_argument('--start',type=int)
    p.add_argument('--n',type=int)
    opts=p.parse_args()
    if opts.start is None:opts.start,opts.n=choose_cycle(opts.source)
    if opts.n is None:raise ValueError('Supply --start and --n together or omit both.')
    export_case(opts.source,opts.start,opts.n,opts.name)
