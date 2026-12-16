"""Use the original vertex/triangle coordinates to measure actual clearances.

Raw triangle-to-sphere and moving self distances use the frozen exact
feature routines. Shoe versus terrain is treated separately. Every support
projection is a lower bound for every point of every STL facet. The upper
bound is a vertex on the original shoe, not a collision-primitive corner.
"""
from relay_verify import open_case
from summit import *
import time,argparse,hashlib
from stl_check import source_pieces,History,sphere
from stl_self import Piece,groups,support

from raw_audit import shoe
from stl_self import nearest_vertex,witnesses,dot,EPS,frame_faces,match_faces
import itertools

# Identical feature search to stl_self, excluding only the physically absent
# head from limb/trunk pairs. Keep the arm/head group for headed controls.
def audit_group(history,pieces,label,verbose=False):
    m=history.model; data=mj.MjData(m)
    ga,gb=groups()[label]
    ga=[s for s in ga if s in pieces];gb=[s for s in gb if s in pieces]
    pairs=[]
    for a,b in itertools.product(ga,gb):
        A=pieces[a];B=pieces[b]
        D=np.linalg.norm(A.centers-B.centers,axis=1)-A.radius-B.radius
        pairs.append((A,B,D))
    pairs.sort(key=lambda x:x[2].min())
    A,B,x=pairs[0]
    incumbent=nearest_vertex(A,B,int(x.argmin()))
    nball=0;nplane=0;ncalls=0;minlb=np.inf
    for A,B,lower in pairs:
        gap=incumbent['clearance_m']
        ix=np.where(lower<=gap+EPS)[0]
        nball+=len(ix)
        minlb=min(minlb,float(lower[lower>gap+EPS].min(initial=np.inf)))
        if len(ix)==0:continue
        n=witnesses(m,data,A,B,ix)
        L=dot(n,B.p[ix]-A.p[ix])-support(B.mesh,-B.direction(n,ix))-support(A.mesh,A.direction(n,ix))
        minlb=min(minlb,float(L.min()))
        if np.any(L<=0.):raise ValueError((A.name,B.name,'nonpositive support',float(L.min())))
        if L.min()>gap+EPS:continue
        nxt=nearest_vertex(A,B,int(ix[L.argmin()]))
        if nxt['clearance_m']<gap:
            incumbent=nxt;gap=incumbent['clearance_m']
        if verbose:print('candidate',A.name,B.name,'L',L.min(),'U',gap,'n',np.sum(L<=gap+EPS),flush=True)
        for j in L.argsort():
            if L[j]>gap+EPS:break
            i=int(ix[j]);nplane+=1
            ia,ib=frame_faces(A,B,i,n[j],gap)
            nxt,calls=match_faces(A,B,i,ia,ib,gap)
            ncalls+=calls
            if nxt is not None:
                incumbent=nxt;gap=incumbent['clearance_m']
    incumbent.update(pairs=len(pairs),pair_frames=len(pairs)*history.nt,post_sphere=nball,
                     post_support_plane=nplane,triangle_queries=ncalls,lower_bound_m=minlb)
    return incumbent

def run(name,subset=None,no_sole=False):
    t=time.time();m,s,cfg,meta,x=open_case(name)
    q=x['qpos']
    raw=source_pieces(m)
    headless=meta['relay']['headless']
    if ('head_link' in raw)==headless:raise ValueError('Head configuration mismatch.')
    h=History(m,q)
    out=dict(source=name,frames=len(q),dt=cfg.dt,qpos_sha256=meta['qhash'],original_meshes=len(raw),
             triangle_count=sum(len(v.tri) for v in raw.values()),source_hashes={k:v.digest for k,v in raw.items()},
             max_xml_vertex_mismatch_m=max(v.mesh_error for v in raw.values()))
    rows=[sphere(mesh,h,cfg.R) for mesh in raw.values()]
    out['sphere']=rows
    out['sphere_min_mm']={label:float(min(row['clearance_m'] for row in rows if label in row['a'])*1000.)
            for label in ['head','torso','shoulder','elbow','wrist','hip','knee','ankle'] if label!='head' or not headless}
    print(name,'sphere',out['sphere_min_mm'],round(time.time()-t,2),flush=True)
    pieces={k:Piece(h,v) for k,v in raw.items()}
    out['self']={}
    for label in (subset or groups()):
        if label=='arm_head' and headless:continue
        row=audit_group(h,pieces,label,verbose=False)
        out['self'][label]=row
        print(name,label,round(1000.*row['clearance_m'],4),row['frame'],round(time.time()-t,2),flush=True)
    out['self_min_mm']={k:1000.*r['clearance_m'] for k,r in out['self'].items()}
    if not no_sole:
        out['shoe']=[shoe(pieces[side+'_ankle_roll_link'],s) for side in ('left','right')]
        print(name,'shoe',[(r['lower_bound_mm'],r['witness_distance_mm']) for r in out['shoe']],flush=True)
    out['passed']=bool(not subset and not no_sole and min(out['self_min_mm'].values())>0.
        and min(row['clearance_m'] for row in rows)>0. and (headless or out['sphere_min_mm']['head']>=15.))
    out['wall_s']=time.time()-t
    suffix='_raw_partial.json' if subset or no_sole else '_raw.json'
    (OUT/(name+suffix)).write_text(json.dumps(out,indent=2),encoding='utf8')
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('--group',nargs='+')
    p.add_argument('--no-sole',action='store_true')
    a=p.parse_args();run(a.name,a.group,a.no_sole)
