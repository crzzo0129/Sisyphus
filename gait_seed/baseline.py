"""Repeat named whole-body controller trials and export traces."""
import argparse
import json
import hashlib
import sys
from dataclasses import asdict,replace as updated
import numpy as np
import mujoco as mj
from walk import Walk, Gains, Scene, run, make, OUT
from scene import build_xml
from audit import audit
from cycle import export_case

def config(name):
    if name=="original":
        return Scene(),Walk(sway=.022),Gains(f_foot_z=.002)
    if name=="clean":
        return (Scene(self_collision=True),Walk(speed=.235,step_t=.38,fy=.07,px=.23,
                 sway=.012487309978415581,sphere_sway=.004475206611570248,hand_ds=.18,double=.14,
                 pz=.699,ang=.39,waist=.27,bx=1.17,hy=.153,hand_clear=.023),
                Gains(f_foot_z=.002,palm_ff=.6,arm_safe=12.,arm_min=.02,arm_max=.74,
                      elbow_yaw=.015,elbow_wn=11.,roll_ratio=.22,yawref=.12))
    if name in ("hold","floor","floor2"):
        cfg,g,k=config("clean")
        cfg=updated(cfg,pad_tau=.018)
        g=updated(g,bx=1.15,speed=.265,hand_ds=.17,hand_clear=.030,recover=.95,stop_cycle=17)
        k=updated(k,palm_ff=1.,wrist_wn=40.,palm_r=.48,sphere_aim=.70)
        if name!="hold":
            cfg=updated(cfg,ball_tau=.016,ball_imp=.90)
            g=updated(g,hand_ds=.15 if name=="floor" else .17,hand_clear=.018,phase_delay=.025)
        return cfg,g,k
    if name=="steep15":
        cfg,g,k=config("floor")
        return (updated(cfg,slope=15.),
                updated(g,speed=.19,stop_cycle=24,px=.269,pz=.691,ang=.49,waist=.28,hz=.71,bx=1.18,
                        fy=.08,hy=.153,sway=g.sway*.08/.07),
                updated(k,mu_foot=.72,lateral_ball_wn=5.))
    if name=="balanced12":
        # Reciprocal integration of the palm loading and terminal knee
        # targets first identified in hand_reach/safety_grid.py.
        cfg,g,k=config("floor")
        return (cfg,updated(g,px=.222,pz=.691),
                updated(k,knee_guard=18.,knee_min=.16,support_N=27.,follow_pos=1.25))
    raise KeyError(name)

def trial(name,tag,duration,*,cfg=None,g=None,k=None,replace=False,do_audit=True,decimation=1):
    base=config(name)
    scene=cfg or base[0]; gait=g or base[1]; gains=k or base[2]
    OUT.mkdir(exist_ok=True)
    outfile=OUT/f'{tag}.npz'
    if not replace and outfile.exists():raise FileExistsError(outfile)
    m=make(scene)
    result,controller,s=run(gait,gains,scene,m,end=duration,stride=decimation,verbose=0,keep=True)
    q=s['qpos']
    meta=dict(method=name,scene=asdict(scene),gait=asdict(gait),gains=asdict(gains),
               version=mj.__version__,step_s=scene.dt*decimation,
               start_pose_error=controller.init_err,time_s=result.time,progress_m=result.qpos[36]-q[0,36],
               max_abs_y_m=float(np.max(abs(q[:,37]))),min_pelvis_m=float(np.min(q[:,2])),
               other_N=float(np.max(s['bad'])),sha256=hashlib.sha256(q.tobytes()).hexdigest())
    print(json.dumps({k:v for k,v in meta.items() if k not in ('gait','gains','scene')},indent=2),flush=True)
    np.savez_compressed(outfile,**s,meta=json.dumps(meta))
    (OUT/f'{tag}.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    if do_audit:audit(tag,scene)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--case',default='original')
    p.add_argument('--tag',default='repeat')
    p.add_argument('--duration',default=25.,type=float)
    p.add_argument('--force',action='store_true')
    p.add_argument('--decimation',default=1,type=int)
    p.add_argument('--no-audit',action='store_true')
    args=p.parse_args()
    trial(args.case,args.tag,args.duration,replace=args.force,do_audit=not args.no_audit,decimation=args.decimation)
