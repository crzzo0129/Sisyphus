"""Use the original vertex/triangle coordinates to measure actual clearances.

Raw triangle-to-sphere and moving self distances use the frozen exact
feature routines. Shoe versus terrain is treated separately. Every support
projection is a lower bound for every point of every STL facet. The upper
bound is a vertex on the original shoe, not a collision-primitive corner.
"""
from verify import open_case
from summit import *
import time,argparse,hashlib
from stl_check import source_pieces,History,sphere
from stl_self import Piece,audit_group,groups,support

def shoe(piece,s):
    n=len(piece.p);idx=np.arange(n)
    center=piece.centers
    ss=np.array([s.project(p) for p in center])
    # Before the crest the increasing-plane envelope is locally exact.
    # A slightly early switch keeps the entire shoe away from the buried
    # ends of the clipped approach boxes. All later samples use the cap.
    pre=ss<s.begin-.32
    a=np.where(pre)[0];b=np.where(~pre)[0]
    low=np.full(n,np.inf);axis=np.zeros((n,3))
    if len(a):
        for k in range(s.pre+1):
            vec=s.normals[k]
            h=(piece.p[a]-s.vertices[k])@vec
            alt=h-support(piece.mesh,-(piece.R[a].transpose(0,2,1)@vec))
            change=alt<low[a]
            low[a]=np.minimum(low[a],alt)
            axis[a[change]]=vec
    if len(b):
        low[b]=-np.inf
        # Each support plane of the complete convex cap lies on or above
        # the solid. Its signed projection underestimates the true distance.
        for delta in (0.,-.05,.05,-.09,.09,-.12,.12):
            at=ss[b]+delta
            if s.g.top=='arc':
                h=np.clip((at-s.begin)/s.g.bend,0.,1.)
                ang=s.delta+s.down*h
                vec=np.stack([-np.sin(ang),np.zeros_like(ang),np.cos(ang)],axis=1)
                d=np.sum((piece.p[b]-s.center)*vec,axis=1)-s.radius
            elif s.g.top=='circlemesh' or s.g.top=='mesh':
                j=np.clip(np.searchsorted(s.knots,at)-1,s.pre,len(s.lengths)-1)
                vec=s.normals[j]
                d=np.sum((piece.p[b]-s.vertices[j])*vec,axis=1)
            else:raise ValueError('Shoe cap bounds only implemented for continuous cap or one mesh.')
            alt=d-support(piece.mesh,-piece.direction(vec,b))
            changed=alt>low[b]
            low[b]=np.maximum(low[b],alt)
            axis[b[changed]]=vec[changed]
    indices=np.argsort(low)[:min(3000,n)]
    rows=piece.direction(axis[indices],indices)
    V=piece.mesh.hull()
    nearest=np.concatenate([np.argmin(z@V.T,axis=1) for z in np.array_split(rows,max(1,len(rows)//128))])
    witness=piece.p[indices]+np.einsum('nij,nj->ni',piece.R[indices],V[nearest])
    actual=s.gap(witness,0.)
    # On flat / rising faces, recover the signed plane penetration.
    # The finite-piece nearest-point convention can disagree at a corner by
    # a tiny amount. A hull vertex still furnishes the physical estimate.
    j=int(actual.argmin())
    return dict(mesh=piece.name,lower_bound_mm=float(low.min()*1000),frame_of_bound=int(low.argmin()),
                witness_distance_mm=float(actual[j]*1000),frame_of_witness=int(indices[j]),
                point=witness[j].tolist(),bound_interval_mm=float((actual[j]-low.min())*1000),
                convention='Signed tangent projection lower bound and a raw-vertex upper witness. Negative means visual penetration.')

def run(name,subset=None,no_sole=False):
    t=time.time();m,s,cfg,meta,x=open_case(name)
    q=x['qpos']
    raw=source_pieces(m)
    h=History(m,q)
    out=dict(source=name,frames=len(q),dt=cfg.dt,qpos_sha256=meta['qhash'],original_meshes=len(raw),
             triangle_count=sum(len(v.tri) for v in raw.values()),source_hashes={k:v.digest for k,v in raw.items()},
             max_xml_vertex_mismatch_m=max(v.mesh_error for v in raw.values()))
    rows=[sphere(mesh,h,cfg.R) for mesh in raw.values()]
    out['sphere']=rows
    out['sphere_min_mm']={label:float(min(row['clearance_m'] for row in rows if label in row['a'])*1000.)
            for label in ['head','torso','shoulder','elbow','wrist','hip','knee','ankle']}
    print(name,'sphere',out['sphere_min_mm'],round(time.time()-t,2),flush=True)
    pieces={k:Piece(h,v) for k,v in raw.items()}
    out['self']={}
    for label in (subset or groups()):
        row=audit_group(h,pieces,label,verbose=False)
        out['self'][label]=row
        print(name,label,round(1000.*row['clearance_m'],4),row['frame'],round(time.time()-t,2),flush=True)
    out['self_min_mm']={k:1000.*r['clearance_m'] for k,r in out['self'].items()}
    if not no_sole:
        out['shoe']=[shoe(pieces[side+'_ankle_roll_link'],s) for side in ('left','right')]
        print(name,'shoe',[(r['lower_bound_mm'],r['witness_distance_mm']) for r in out['shoe']],flush=True)
    out['passed']=bool(not subset and not no_sole and min(out['self_min_mm'].values())>0.
        and min(row['clearance_m'] for row in rows)>0. and out['sphere_min_mm']['head']>=15.)
    out['wall_s']=time.time()-t
    suffix='_raw_partial.json' if subset or no_sole else '_raw.json'
    (OUT/(name+suffix)).write_text(json.dumps(out,indent=2),encoding='utf8')
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('--group',nargs='+')
    p.add_argument('--no-sole',action='store_true')
    a=p.parse_args();run(a.name,a.group,a.no_sole)
