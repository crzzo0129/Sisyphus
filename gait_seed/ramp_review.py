"""Closed-loop trace verification with unbroken control replay on the static ramp."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import mujoco as mj
from terrain import Scene,Grade,Surface,make_ramp,ramp_xml,floor_names,OUT
from audit import audit
from windows import summarize
from clearance import check

def model_for(name):
    meta=json.loads((OUT/f'{name}.json').read_text(encoding='utf8'))
    scene=Scene(**meta['scene']);surface=Surface(Grade(**meta['grade']))
    return make_ramp(scene,surface,tile9=meta['plan'].get('tile9',False)),scene,surface,meta

def replay(name,model=None,*,write_xml=False,full=True):
    reconstructed,scene,surface,meta=model_for(name)
    m=reconstructed if model is None else model
    if write_xml:
        (OUT/f'{name}_scene.xml').write_text(ramp_xml(scene,surface,tile9=meta['plan'].get('tile9',False)),encoding='utf8')
    s=dict(np.load(OUT/f'{name}.npz'))
    q=s['qpos'];v=s['qvel'];ctrl=s['ctrl']
    stride=int(round(meta['step_s']/scene.dt))
    d=mj.MjData(m)
    d.qpos[:]=q[0];d.qvel[:]=v[0]
    d.ctrl[:]=q[0,7:36]
    mj.mj_forward(m,d)
    errors=np.zeros((len(q),2))
    floor_ids={m.geom(label).id:j for j,label in enumerate(floor_names(surface))}
    stone=m.geom('ball').id
    feet={m.geom(s+'_foot').id:i for i,s in enumerate(['left','right'])}
    normal=np.zeros((len(q),3,len(floor_ids)))
    cf=np.zeros(6);applied=0.
    for i in range(len(q)):
        errors[i]=np.max(abs(q[i]-d.qpos)),np.max(abs(v[i]-d.qvel))
        if i%stride==0:
            mj.mj_forward(m,d)
            d.ctrl[:]=ctrl[i]
        mj.mj_forward(m,d)
        applied=max(applied,np.max(abs(d.xfrc_applied)),np.max(abs(d.qfrc_applied)))
        for j,c in enumerate(d.contact):
            a,b=c.geom1,c.geom2
            if b in floor_ids:a,b=b,a
            if a not in floor_ids or (b!=stone and b not in feet):continue
            idx=2 if b==stone else feet[b]
            mj.mj_contactForce(m,d,j,cf)
            normal[i,idx,floor_ids[a]]+=cf[0]
        mj.mj_step(m,d)
    err=errors.max(axis=0)
    stations=np.array([surface.project(x) for x in q[:,36:39]])
    s1=surface.project(d.qpos[36:39])
    angles=np.array([surface.angle(x) for x in stations])
    distance=stations-scene.R*angles
    distance-=distance[0]
    ball_ground=normal[:,2]
    core=(s['t']>=meta['gait']['start']+meta['gait']['ramp'])&(s['t']<meta['gait']['start']+2*meta['gait']['step_t']*meta['gait']['stop_cycle'])
    masks=dict(
        approach=core&(stations<surface.g.start),
        transition=core&(stations>=surface.g.start)&(s['station']<surface.end),
        upper=core&(s['station']>=surface.end),
        hold=s['t']>meta['gait']['start']+meta['gait']['ramp']+2*meta['gait']['step_t']*meta['gait']['stop_cycle']+.25)
    if full:
        contact=dict(np.load(OUT/f'{name}_contact.npz'))
    windows={}
    for label,mask in masks.items():
        if not np.any(mask):continue
        idx=np.flatnonzero(mask)
        i,j=idx[0],idx[-1]
        row=dict(start_s=float(s['t'][i]),end_s=float(s['t'][j]+scene.dt),
                 delta_center_arc_m=float(distance[j]-distance[i]),
                 mean_forward_speed_mps=float(np.mean(v[mask,35]*np.cos(angles[mask])+v[mask,37]*np.sin(angles[mask]))),
                 max_lateral_m=float(np.max(abs(q[mask,37]))),
                 peak_rollback_m=float(np.max(np.maximum.accumulate(distance[mask])-distance[mask])),
                 ground_load_min_max_N=[float(f(ball_ground[mask].sum(axis=1))) for f in (np.min,np.max)])
        if full:
            N=contact['pad_N'][mask].sum(axis=2)
            foot=contact['foot_N'][mask]
            row.update(
                torso_pitch_median_deg=float(np.median(contact['torso'][mask])),
                palm_wide_impulse_fraction=float(np.sum(N*contact['wide'][mask])/N.sum()),
                palm_slip_mps=float(np.sum(N*contact['hand_slip'][mask])/N.sum()),
                sole_slip_mps=float(np.sum(foot*contact['foot_slip'][mask])/foot.sum()),
                unplanned_palm_fraction=float(np.sum(N*(s['w_hand'][mask]<1.e-6))/N.sum()),
                weak_fraction=float(np.mean(np.max(N,axis=1)<10.)))
        windows[label]=row
    report=dict(qpos_max_error=float(err[0]),qvel_max_error=float(err[1]),
                replay_steps=len(q),root_joint_free=bool(m.jnt_type[0]==mj.mjtJoint.mjJNT_FREE),
                sphere_joint_free=bool(m.jnt_type[-1]==mj.mjtJoint.mjJNT_FREE),
                applied_force_peak=float(applied),gravity=m.opt.gravity.tolist(),
                qhash_match=hashlib.sha256(q.tobytes()).hexdigest()==meta['qhash'],
                center_arc_m=float(s1-scene.R*surface.angle(s1)-stations[0]+scene.R*angles[0]),
                full_geometry_segments=ball_ground.shape[1],
                visited_by_ball=int((ball_ground.max(axis=0)>1.).sum()),
                visited_by_feet=int((normal[:,:2].max(axis=(0,1))>1.).sum()),
                min_ball_ground_N=float(np.min(ball_ground.sum(axis=1))),
                max_ball_ground_N=float(np.max(ball_ground.sum(axis=1))),
                dual_ground_samples=int(((ball_ground>1.).sum(axis=1)>=2).sum()),windows=windows)
    (OUT/f'{name}_replay.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    np.savez_compressed(OUT/f'{name}_replay.npz',t=s['t'],errors=errors,station=stations,center_arc=distance,
                        grade=scene.slope+np.rad2deg(angles),contact_N=normal)
    print(json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--replay-only',action='store_true')
    p.add_argument('--geometry-stride',type=int,default=1)
    p.add_argument('--xml',action='store_true')
    a=p.parse_args()
    m,cfg,surf,meta=model_for(a.name)
    if not a.replay_only:
        audit(a.name,cfg,model=m,surface=surf)
        summarize(a.name)
        if a.geometry_stride:check(a.name,stride=a.geometry_stride,scene=cfg,model=m)
    replay(a.name,m,write_xml=a.xml,full=not a.replay_only)
