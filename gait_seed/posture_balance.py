"""World-vertical posture and moment balance of the rolling push.

The force-weighted sole-center height defines the horizontal reference plane.
In the sagittal plane the total foot wrench intersects it at x_front. This
intercept is an equivalent line of action and need not coincide with the mean
of raw normal-contact positions on a sloped floor. No balance term is imposed
on the simulation. The analysis uses only measured forces and kinematics.
"""
import json,argparse
import numpy as np
from ramp_review import model_for,OUT,mj

def summarize(name):
    m,cfg,surface,meta=model_for(name)
    d=mj.MjData(m)
    trace=np.load(OUT/(name+'.npz'))
    contact=np.load(OUT/(name+'_contact.npz'))
    replay=json.loads((OUT/(name+'_replay.json')).read_text())
    t,q,F,M=[trace[k] for k in ('t','qpos','F','M')]
    xyz=contact['site_xyz']
    pressure=contact['foot_N']
    scans=contact['torso']
    n=len(t)
    rid=m.body('pelvis').id
    mass=m.body_subtreemass[rid]
    g=np.linalg.norm(m.opt.gravity)
    up=-m.opt.gravity/g
    forward=np.cross([0.,1.,0.],up)
    pieces=[m.geom(k+'_foot') for k in ('left','right')]
    com=np.empty((n,3))
    toe=np.empty((n,2))
    mats=np.empty((2,9))
    for j,p in enumerate(pieces):mj.mju_quat2Mat(mats[j],p.quat)
    for i in range(n):
        d.qpos[:]=q[i]
        mj.mj_kinematics(m,d)
        mj.mj_comPos(m,d)
        com[i]=d.subtree_com[rid]
        for j,p in enumerate(pieces):
            b=int(p.bodyid[0]);R=d.xmat[b].reshape(3,3)
            toe[i,j]=forward@(d.xpos[b]+R@p.pos)+np.abs(forward@R@mats[j].reshape(3,3))@p.size
    weight=pressure/np.maximum(pressure.sum(axis=1,keepdims=True),1.e-8)
    foot_center=(weight[:,:,None]*xyz[:,:2]).sum(axis=1)
    arm_moment=np.cross(xyz[:,2:]-foot_center[:,None,:],F[:,2:])+M[:,2:]
    foot_moment=np.cross(xyz[:,:2]-foot_center[:,None,:],F[:,:2])+M[:,:2]
    fz=F[:,:2].sum(axis=1)@up
    if np.min(fz)<=1.:raise ValueError('Ground load required for sagittal intercept.')
    delta=-foot_moment.sum(axis=1)[:,1]/fz
    arm_force=F[:,2:].sum(axis=1)
    hand_y=arm_moment.sum(axis=1)[:,1]+delta*(arm_force@up)
    x_com=(com-foot_center)@forward
    x_support=x_com-delta
    x_toe=com@forward-np.max(np.where(pressure>=10.,toe,-np.inf),axis=1)
    predicted=-hand_y/(mass*g)
    residual=x_support*mass*g+hand_y
    windows=dict(whole=dict(start_s=0.,end_s=float(t[-1]+cfg.dt)),**replay['windows'])
    summary=dict(name=name,robot_mass_kg=float(mass),
       definition='Offsets positive horizontally uphill. The ground resultant intersects a horizontal plane through the pressure-weighted sole sites. The quasi-static estimate balances the measured hand moment with gravity. Instantaneous residuals include robot acceleration and joint motion.',
       windows={})
    for label,w in windows.items():
        mask=(t>=w['start_s']-1.e-9)&(t<w['end_s']-1.e-9)
        if not np.any(mask):continue
        avg=lambda a:float(np.mean(a[mask]))
        pcts=lambda a:np.percentile(a[mask],[5,50,95]).tolist()
        summary['windows'][label]=dict(
            torso_world_deg_p05_median_p95=pcts(scans),
            com_ahead_of_sole_sites_mm=1000.*avg(x_com),
            com_ahead_of_ground_resultant_mm=1000.*avg(x_support),
            com_ahead_of_ground_resultant_mm_p05_median_p95=pcts(x_support*1000.),
            fraction_com_ahead_of_foremost_loaded_toe=avg(x_toe>0.),
            com_ahead_of_foremost_loaded_toe_mm=1000.*avg(x_toe),
            hand_load_predicted_offset_mm=1000.*avg(predicted),
            hand_moment_about_support_Nm=avg(hand_y),
            mean_moment_residual_Nm=avg(residual),
            mean_abs_moment_residual_Nm=avg(abs(residual)),
            mean_hands_reaction_horizontal_N=avg(arm_force@forward),
            mean_hands_reaction_vertical_N=avg(arm_force@up))
        r=summary['windows'][label]
        print(label,'pitch, actual offset, predicted offset, mean moment residual',*[round(x,4) for x in
              (r['torso_world_deg_p05_median_p95'][1],r['com_ahead_of_ground_resultant_mm'],
               r['hand_load_predicted_offset_mm'],r['mean_moment_residual_Nm'])])
    (OUT/(name+'_balance.json')).write_text(json.dumps(summary,indent=2),encoding='utf8')
    np.savez_compressed(OUT/(name+'_balance.npz'),t=t,com=com,sole_center=foot_center,
                        forward=forward,up=up,toe_x=toe,com_x_rel_sole=x_com,com_x_rel_support=x_support,
                        equivalent_support_offset=delta,quasistatic_offset=predicted,
                        hand_moment_y=hand_y,residual_moment_y=residual)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('trace')
    summarize(p.parse_args().trace)
