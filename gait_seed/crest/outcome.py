"""Measure actual cessation of pushing, coast and the standing posture."""
from verify import open_case
from summit import *
import argparse

def switches(force,weight,dt):
    fraction=force/np.maximum(1.e-8,force.sum(axis=1,keepdims=True))
    tag=np.zeros(len(force),dtype=int)
    for i in range(2):tag[(fraction[:,i]>=.7)&(force[:,i]>12.)]=i+1
    edges=np.r_[0,np.flatnonzero(tag[1:]!=tag[:-1])+1,len(tag)]
    previous=0;end=0;both=[]
    for a,b in zip(edges[:-1],edges[1:]):
        if not tag[a] or b-a<round(.03/dt):continue
        if previous and previous!=tag[a]:
            overlap=weight[max(0,end-round(.04/dt)):a+round(.04/dt)].min(axis=1)>10.
            r=np.diff(np.r_[0,overlap.astype(int),0])
            both.append(dt*float((np.where(r==-1)[0]-np.where(r==1)[0]).max()) if overlap.any() else 0.)
        previous=tag[a];end=b
    return dict(events=len(both),dual_load=sum(k>0. for k in both),
                median_overlap_ms=1000.*float(np.median(both)) if both else None)

def summarize(name):
    m,s,cfg,meta,x=open_case(name)
    a=np.load(OUT/(name+'_audit.npz'));v=x['qvel'];q=x['qpos'];t=x['t']
    report=json.loads((OUT/(name+'_audit.json')).read_text())
    if report['qpos_sha256']!=meta['qhash']:raise ValueError('State mismatch.')
    dt=cfg.dt;F=a['sphere_wrench'];hand=a['hand_N'];grade=a['grade_ball']
    angle=np.deg2rad(grade-cfg.slope)
    e=np.stack([np.cos(angle),np.zeros_like(t),np.sin(angle)],axis=1)
    push=np.maximum(0.,np.einsum('nkj,nj->nk',F[:,:2,:3],e))
    w=np.einsum('nkj,nj->nk',F[:-1],.5*(v[:-1,35:41]+v[1:,35:41]))*dt
    mask=grade>=5.
    last=np.where(hand.sum(axis=1)>1.e-6)[0][-1]+1
    if last>=len(t):raise ValueError('No release detected.')
    speed=np.linalg.norm(v[:,35:38],axis=1)
    spin=np.linalg.norm(v[:,38:41],axis=1)
    motion=np.maximum.accumulate(speed[::-1])[::-1]
    still=np.flatnonzero((motion<.005)&(np.arange(len(t))>=last))
    kinetic=.5*cfg.mass*(speed**2+cfg.kappa*cfg.R**2*spin**2)
    d=mj.MjData(m);d.qpos[:]=q[-1];mj.mj_forward(m,d)
    data=dict(source=name,qhash=meta['qhash'],physical_checks=report['checks'],
              handoffs_gravity_loaded=switches(push[mask],hand[mask],dt),
              handoffs_whole=switches(push,hand,dt),first_full_release_s=float(t[last]),
              release_speed_m_s=float(speed[last]),center_progress_after_release_m=float(a['ball_center_path'][-1]-a['ball_center_path'][last]),
              final_speed_mm_s=1000.*float(speed[-1]),first_stable_below_5mm_s=float(t[still[0]]) if len(still) else None,
              stable_below_5mm_s_duration=float(t[-1]-t[still[0]]+dt) if len(still) else 0.,
              first_rest_energy_J=float(kinetic[last]),residual_kinetic_J=float(kinetic[-1]),
              coast_surface_work_J=float(w[last:,2].sum()),coast_hands_work_J=float(w[last:,:2].sum()),
              coast_extra_work_J=float(w[last:,3].sum()),max_abs_grade_in_coast=float(abs(grade[last:]).max()),
              final_feet_box_gap_to_deck_m=a['footprint_gap'][-1].tolist(),
              final_pelvis_height_m=float((d.qpos[:3]-s.last)@(-m.opt.gravity/9.81)),
              final_knee_rad=q[-1,[10,16]].tolist(),
              final_torso_pitch_deg=float(a['torso_world_pitch'][-1]),hands=[])
    for i,side in enumerate(('left','right')):
        p=d.site(side+'_palm').xpos;elbow=d.body(side+'_elbow_link').xpos
        shoulder=d.body(side+'_shoulder_pitch_link').xpos
        gap=min(mj.mj_geomDistance(m,d,m.geom(f'{side}_pad_{j}').id,m.geom('ball').id,2.,None) for j in range(9))
        data['hands'].append(dict(side=side,nearest_gap_to_ball_m=float(gap),
             wrist_below_shoulder_m=float((shoulder-p)@(-m.opt.gravity/9.81)),
             wrist_forward_of_shoulder_m=float((p-shoulder)@s.tangent),
             wrist_below_elbow_m=float((elbow-p)@(-m.opt.gravity/9.81))))
    data['tracked_stop_energy_residual_J']=float(
        kinetic[-1]-kinetic[last]-cfg.mass*m.opt.gravity@(q[-1,36:39]-q[last,36:39])-w[last:].sum())
    (OUT/(name+'_outcome.json')).write_text(json.dumps(data,indent=2),encoding='utf8')
    print(name,data['handoffs_gravity_loaded'],data['center_progress_after_release_m'],
          data['first_stable_below_5mm_s'],data['first_rest_energy_J'],data['coast_surface_work_J'])
    return data

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name',nargs='+')
    for n in p.parse_args().name:summarize(n)
