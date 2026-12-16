"""Necessary arm-reach condition for negative rolling effort at a spherical point.

Condition only concerns shoulder and sphere positions sampled in a trajectory.
Joint limits, body interference and actuator limits are relaxed. The entire
stock articulated chain is replaced by a ball with the sum-of-lengths radius.
At an ideal point C-R*n with inward unit normal n, negative drive requires
(T + mu*up) dot n < mu. Minimize distance to this spherical cap analytically.
"""
from verify import open_case
from summit import *
from itertools import product
import argparse

def reach(m,side):
    j=m.body(side+'_wrist_yaw_link').id
    shoulder=m.body(side+'_shoulder_pitch_link').id
    far=0.
    for i in range(9):
        g=m.geom(f'{side}_pad_{i}').id
        if m.geom_bodyid[g]!=j:raise ValueError('Unexpected tile attachment.')
        rot=np.empty(9);mj.mju_quat2Mat(rot,m.geom_quat[g])
        vertices=m.geom_pos[g]+(np.asarray(list(product([-1.,1.],repeat=3)))*m.geom_size[g])@rot.reshape(3,3).T
        far=max(far,float(np.linalg.norm(vertices,axis=1).max()))
    upper=0.;chain=[]
    while j!=shoulder:
        if j==0:raise ValueError('Shoulder not on the wrist chain.')
        k=m.body_jntadr[j]
        if m.body_jntnum[j]!=1 or m.jnt_type[k]!=mj.mjtJoint.mjJNT_HINGE or np.linalg.norm(m.jnt_pos[k])>1.e-12:
            raise ValueError('Expected one revolute joint at body origin.')
        d=float(np.linalg.norm(m.body_pos[j]))
        chain.append((m.body(j).name,d));upper+=d;j=m.body_parentid[j]
    return shoulder,upper,far,chain

def cap_distance(D,T,up,mu,radius):
    length=np.sqrt(1.+mu*mu)
    direction=(T+mu*up)/length
    bound=mu/length
    norm=np.linalg.norm(D,axis=1);parallel=D@direction
    perp=np.linalg.norm(D-np.outer(parallel,direction),axis=1)
    max_dot=np.where(parallel<=bound*norm,norm,parallel*bound+perp/length)
    return np.sqrt(np.maximum(0.,norm*norm+radius*radius-2.*radius*max_dot))

def evaluate(name):
    m,s,cfg,meta,x=open_case(name)
    a=np.load(OUT/(name+'_audit.npz'))
    q=x['qpos'];t=x['t']
    i0=np.flatnonzero(a['ball_station']>=s.end)[0]
    i1=np.flatnonzero(a['hand_N'].sum(axis=1)>1.e-6)[-1]+1
    indices=np.arange(i0,i1)
    d=mj.MjData(m)
    info=dict(trace=name,qhash=meta['qhash'],start_s=float(t[i0]),end_s=float(t[i1-1]+cfg.dt),
              frames=len(indices),mu=cfg.mu_palm,arms={},
              assumption='Ideal spherical contact at C-R*n. Fixed sampled shoulders, all joint limits and self-collision ignored. Bound applies to changing arm joint angles only, not to body repositioning or altered palm geometry.')
    up=-m.opt.gravity/np.linalg.norm(m.opt.gravity)
    armdata={side:reach(m,side) for side in ('left','right')}
    D=np.empty((len(indices),2,3))
    for j,i in enumerate(indices):
        d.qpos[:]=q[i]
        mj.mj_kinematics(m,d)
        for k,side in enumerate(armdata):D[j,k]=q[i,36:39]-d.xpos[armdata[side][0]]
    for j,(side,(_,L,ext,chain)) in enumerate(armdata.items()):
        required=cap_distance(D[:,j],s.tangent,up,cfg.mu_palm,cfg.R)
        flush=cap_distance(D[:,j],s.tangent,up,cfg.mu_palm,cfg.R+.105)
        index=int(required.argmin())
        info['arms'][side]=dict(chain=chain,wrist_upper_bound_m=L,tile_extent_m=ext,
                total_reach_upper_m=L+ext,minimum_required_m=float(required[index]),
                minimum_missing_m=float(required[index]-L-ext),when_closest_s=float(t[i0+index]),
                minimum_missing_flush_center_m=float(flush.min()-L),
                closest_D_world_m=D[index,j].tolist())
    info['all_out_of_reach']=bool(all(v['minimum_missing_m']>0. for v in info['arms'].values()))
    (OUT/(name+'_reach.json')).write_text(json.dumps(info,indent=2),encoding='utf8')
    print(name,*[round(x['minimum_missing_m'],6) for x in info['arms'].values()],info['all_out_of_reach'])
    return info

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tags',nargs='+')
    for tag in p.parse_args().tags:evaluate(tag)
