"""Probe geometry at momentary support gaps using the recorded poses.

Contact *forces* always come from the independent full replay. For the
nearby collision geometry use only forward kinematics at individual frames.
The boulder/box and boulder/capsule gaps are analytic. The cylinder-to-box
gap uses the exact piecewise quadratic minimum over the cylinder axis and
is valid for the lateral surface away from the finite ends.
"""
from relay_verify import open_case,OUT,mj,np
from relay_full import get
import argparse,json

def line_box(origin,direction,ext,half):
    """Minimum distance from a line segment to an axis-aligned box."""
    split=[-half,half]
    for i,d in enumerate(direction):
        if abs(d)>1.e-12:
            for side in (-ext[i],ext[i]):
                u=(side-origin[i])/d
                if -half<u<half:split.append(float(u))
    split.sort()
    candidates=list(split)
    for low,high in zip(split,split[1:]):
        p=origin+.5*(low+high)*direction
        outside=np.abs(p)>ext
        a=direction[outside];b=(origin-np.sign(p)*ext)[outside]
        norm2=a@a
        if norm2>1.e-16:
            u=-(a@b)/norm2
            if low<u<high:candidates.append(float(u))
    delta=origin+np.array(candidates)[:,None]*direction
    nearest=np.clip(delta,-ext,ext)
    dist=np.linalg.norm(delta-nearest,axis=1)
    i=int(np.argmin(dist))
    return float(dist[i]),candidates[i],nearest[i]

def sphere_gap(m,d,g,ball):
    c=d.geom_xpos[g];rot=d.geom_xmat[g].reshape(3,3)
    p=rot.T@(d.geom_xpos[ball]-c)
    if m.geom_type[g]==mj.mjtGeom.mjGEOM_BOX:
        sep=np.linalg.norm(p-np.clip(p,-m.geom_size[g],m.geom_size[g]))
    elif m.geom_type[g]==mj.mjtGeom.mjGEOM_CAPSULE:
        r,L=m.geom_size[g,:2]
        p[2]-=np.clip(p[2],-L,L)
        sep=np.linalg.norm(p)-r
    else:raise ValueError('Expected oriented box tiles and the sternum capsule.')
    return float(sep-m.geom_size[ball,0])

def crown_gap(m,d,g,crown):
    c=d.geom_xpos[crown];direction=d.geom_xmat[crown].reshape(3,3)[:,2]
    p=d.geom_xpos[g];A=d.geom_xmat[g].reshape(3,3)
    R,H=m.geom_size[crown,:2]
    v,u,near=line_box(A.T@(c-p),A.T@direction,m.geom_size[g],H)
    assert abs(u)<H-.1
    return float(v-R),float(u),near

def box_bound(m,d,i,j):
    """Conservative Euclidean separation lower bound for two oriented boxes."""
    if not all(m.geom_type[k]==mj.mjtGeom.mjGEOM_BOX for k in (i,j)):raise ValueError('Boxes only.')
    A=d.geom_xmat[i].reshape(3,3);B=d.geom_xmat[j].reshape(3,3)
    edge=np.cross(A.T[:,None,:],B.T[None,:,:]).reshape(-1,3)
    v=np.vstack([A.T,B.T,edge]);L=np.linalg.norm(v,axis=1)
    v=v[L>1.e-9]/L[L>1.e-9,None]
    extent=np.abs(v@A)@m.geom_size[i]+np.abs(v@B)@m.geom_size[j]
    return float((np.abs(v@(d.geom_xpos[i]-d.geom_xpos[j]))-extent).max())

def probe(name):
    m,s,sc,meta,x=open_case(name);d=mj.MjData(m)
    assert s.g.top=='arc'
    audit=get(name,'_audit')
    assert audit['qpos_sha256']==meta['qhash'] and audit['checks']['actual_replay']
    a=np.load(OUT/(name+'_audit.npz'))
    t=x['t'];q=x['qpos']
    drive=a['hand_N'].sum(axis=1)+a['chest_N']
    foot=a['ground_N'][:,:2];feet=foot.sum(axis=1)
    lost_drive=(a['grade_ball']>=5.)&(drive<10.)
    lost_foot=feet<10.
    names=['left','right']
    soles=[m.geom(side+'_foot').id for side in names]
    tiles=[m.geom(side+'_pad_'+str(i)).id for side in names for i in range(9)]
    torso=m.geom('chest_pad').id;ball=m.geom('ball').id;crown=m.geom('crown').id
    boxes=[m.geom(label).id for label in s.faces if label!='crown']
    def sample(i,which):
        d.qpos[:]=q[i];mj.mj_fwdPosition(m,d)
        row=dict(time_s=float(t[i]),upper_support_N=float(drive[i]),both_feet_N=float(feet[i]),
                 grade_deg=float(a['grade_ball'][i]))
        if which=='upper':
            gaps=[sphere_gap(m,d,id,ball) for id in [*tiles,torso]]
            idx=int(np.argmin(gaps))
            row.update(nearest_geom=m.geom([*tiles,torso][idx]).name,
                       min_upper_gap_um=1.e6*gaps[idx],palm_gaps_um=[1.e6*min(gaps[:9]),1.e6*min(gaps[9:18])],
                       chest_gap_um=1.e6*gaps[-1])
        else:
            gaps=[crown_gap(m,d,g,crown) for g in soles]
            g=int(np.argmin([r[0] for r in gaps]));v,u,p=gaps[g]
            foot=soles[g]
            station=s.project(d.geom_xpos[foot])
            if not s.begin+.12<station<s.end-.12:raise ValueError('Inspect the adjacent straight or deck separately.')
            lower=min(box_bound(m,d,i,j) for i in soles for j in boxes)
            if lower<=v:raise ValueError('An adjacent ground box may be closer than the cylinder.')
            row.update(foot=names[g],axis_offset_m=u,sole_center_station_m=float(station),
                       closest_local_sole_mm=(1000.*p).tolist(),cylinder_gap_um=1.e6*v,
                       other_cylinder_gap_um=1.e6*gaps[1-g][0],noncylinder_box_lower_bound_um=1.e6*lower)
        def counted(pair):
            if which=='upper':return ball in pair and any(z in pair for z in [*tiles,torso])
            return (crown in pair or any(z in pair for z in boxes)) and any(z in pair for z in soles)
        row['geometric_contact_count']=sum(counted((g.geom1,g.geom2)) for g in d.contact)
        return row
    events=[]
    for tag,mask in [('upper',lost_drive),('foot',lost_foot)]:
        for i in np.flatnonzero(mask):
            events.append(dict(body=tag,index=int(i),frame=sample(i,tag),
                      previous=sample(i-1,tag),following=sample(i+1,tag)))
    row=dict(name=name,qhash=meta['qhash'],lost_hand_and_chest_frames=int(sum(lost_drive)),
        lost_foot_frames=int(sum(lost_foot)),events=events,
        min_foot_N=float(feet.min()),min_upper_while_loaded_N=float(drive[a['grade_ball']>=5.].min()))
    print(name,[(e['body'],e['frame']['time_s'],round(e['frame'].get('min_upper_gap_um',e['frame'].get('cylinder_gap_um')),2)) for e in events])
    return row

def report(tag,names):
    out=OUT/(tag+'.json')
    if out.exists():raise FileExistsError(out)
    notes=['The support criterion is 10 N on both feet together and 10 N on palms and chest together whenever the ball grade is at least 5 degrees.',
           'Positive gap means geometric separation. Negative gap means penetration under compliant contact.',
           'The cylinder gap uses the lateral face. Coordinate checks exclude its end caps. Separating-axis bounds verify the other ground boxes are farther away.']
    result=dict(notes=notes,rows=[probe(n) for n in names])
    out.write_text(json.dumps(result,indent=2),encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('names',nargs='+')
    report(**vars(p.parse_args()))
