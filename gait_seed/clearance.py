"""Convex-geometry clearance check for disjoint moving parts in a saved trace.

Adjacent motor housings and intentionally contacting foot/floor and palm/stone
pairs are excluded. The simulation itself already checks the main contacts
and arm-vs-torso pairs. Here we explicitly inspect other separated surfaces,
including the separation of the two knees.
"""
from scene import *
import itertools,json,argparse

def groups(m):
    cells=sum(m.geom(j).name.startswith('left_pad_') for j in range(m.ngeom))
    arms = [[m.geom('shell_'+side+'_'+x+'_link').id for x in
             ('shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw')]
            + [m.geom(side+'_bracket').id]+[m.geom(f'{side}_pad_{k}').id for k in range(cells)] for side in SIDES]
    legs = [[m.geom('shell_'+side+'_'+x+'_link').id for x in
             ('hip_pitch','hip_roll','hip_yaw','knee','ankle_pitch','ankle_roll')]
            + [m.geom(side+'_foot').id] for side in SIDES]
    torso = [m.geom('shell_'+b).id for b in ('torso_link','logo_link','head_link','waist_yaw_link','waist_roll_link','pelvis','pelvis_contour_link')]
    sphere = m.geom('ball').id
    return dict(arms_trunk = (arms[0]+arms[1], torso), arms_legs = (arms[0]+arms[1], legs[0]+legs[1]),
                arms_arms = (arms[0],arms[1]), legs_legs = (legs[0],legs[1]),
                knees_trunk = (legs[0][3:]+legs[1][3:],torso),
                sphere_rest = ([sphere], [j for j in range(m.ngeom)
                                             if m.geom(j).name.startswith('shell_')]),
                sphere_bracket = ([sphere],[m.geom(s+'_bracket').id for s in SIDES]))

def check(name,stride=10,scene=None,*,model=None):
    s=np.load(OUT/f'{name}.npz')
    if scene is None:
        scene = Scene(**json.loads(str(s['meta']))['scene']) if 'meta' in s else Scene(self_collision=True)
    m=make(scene) if model is None else model;d=mj.MjData(m)
    gs=groups(m)
    A=[];B=[]; labels=[]
    for key,pairs in gs.items():
        for i,j in itertools.product(*pairs):
            A.append(i);B.append(j);labels.append(key)
    A=np.array(A);B=np.array(B)
    radii=m.geom_rbound[A]+m.geom_rbound[B]
    qpos=s['qpos']
    distances={k:.20 for k in gs}
    nearest={k:None for k in gs}
    # Bound tests only reduce calls, the final distances come from MuJoCo.
    for f in range(0,len(qpos),stride):
        d.qpos[:]=qpos[f]
        mj.mj_fwdPosition(m,d)
        lo=np.linalg.norm(d.geom_xpos[A]-d.geom_xpos[B],axis=1)-radii
        for idx in np.where(lo<.20)[0]:
            k=labels[idx]
            if lo[idx] > distances[k]:continue
            a,b=A[idx],B[idx]
            bound=max(.002,distances[k]+1e-6)
            distance=mj.mj_geomDistance(m,d,a,b,bound,None)
            if distance<distances[k]:
                distances[k]=distance
                nearest[k]=dict(frame=f,a=m.geom(a).name,b=m.geom(b).name,distance_m=distance)
    record=dict(frame_stride=stride,upper_bound_m=.20,frames_checked=len(range(0,len(qpos),stride)),
                pairs_checked=len(A),closest=nearest)
    print(json.dumps(record))
    (OUT/f'{name}_clearance.json').write_text(json.dumps(record,indent=2),encoding='utf8')
    return record

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('trace');parser.add_argument('--stride',type=int,default=10)
    opts=parser.parse_args();check(opts.trace,opts.stride)
