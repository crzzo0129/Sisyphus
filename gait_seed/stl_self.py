"""Disjoint raw STL part pairs and visual clearance to the physical slope.

The raw binary STL vertex transforms are checked against the compiled mesh.
Bounding balls and oriented support planes reject frames that provably cannot
improve the best gap. A MuJoCo witness is just a direction proposal. All bounds
and closest points are recomputed from the original mesh coordinates.
"""
import argparse,json,itertools,time
import numpy as np
from scipy.spatial import cKDTree
from stl_check import broad_model,point_triangle,EPS,sq,dot,div,OUT,SIDES,mj

def closest_pair(T,B):
    """Return the closest features of corresponding strictly separated triangles."""
    best=np.inf; record=None
    def improve(d,a,b):
        nonlocal best,record
        ix=int(d.argmin())
        if d[ix]<best:
            best=d[ix]
            record=ix,a[ix].copy(),b[ix].copy()
    for j in range(3):
        P=T[:,j];D,Q=point_triangle(P,B);improve(D,P,Q)
        P=B[:,j];D,Q=point_triangle(P,T);improve(D,Q,P)
    # Interior edge-edge candidates. Endpoints were covered above.
    for i in range(3):
        a=T[:,i];u=T[:,(i+1)%3]-a
        for j in range(3):
            b=B[:,j];v=B[:,(j+1)%3]-b
            n=np.cross(u,v);den=sq(n)
            s=div(dot(np.cross(b-a,v),n),den)
            t=div(dot(np.cross(b-a,u),n),den)
            valid=(den>0.)&(s>0.)&(s<1.)&(t>0.)&(t<1.)
            U=a+s[:,None]*u
            V=b+t[:,None]*v
            improve(np.where(valid,sq(U-V),np.inf),U,V)
    return float(np.sqrt(best)),*record

def support(piece,axis):
    """Farthest projection of the local raw vertex set for every input direction."""
    V=piece.hull()
    y=np.empty(len(axis))
    for i in range(0,len(axis),256):
        y[i:i+256]=(axis[i:i+256]@V.T).max(axis=1)
    return y

class Piece:
    def __init__(self,history,mesh):
        self.mesh=mesh
        self.name=mesh.name
        self.gid=mesh.gid
        self.p=history.p[:,mesh.bid]
        self.R=history.r[:,mesh.bid]
        self.v=mesh.v
        self.f=mesh.f
        self.tree=cKDTree(self.v)
        self.center=(self.v.min(axis=0)+self.v.max(axis=0))*.5
        self.radius=float(np.sqrt(sq(self.v-self.center).max()))
        self.centers=self.p+self.R@self.center
        # MuJoCo centers its mesh and stores a separate local transform.
        m=history.model
        Q=np.empty(9)
        mj.mju_quat2Mat(Q,m.geom_quat[self.gid])
        self.gR=(self.R@Q.reshape(3,3)).reshape(-1,9)
        self.go=self.p+self.R@m.geom_pos[self.gid]
    def world(self,local,i):return self.p[i]+local@self.R[i].T
    def direction(self,n,ix):return np.einsum('ni,nij->nj',n,self.R[ix])

def groups():
    def pieces(side,keys):return [side+'_'+k+'_link' for k in keys.split()]
    arm=lambda s:pieces(s,'shoulder_yaw elbow wrist_roll wrist_pitch wrist_yaw')
    leg=lambda s:pieces(s,'hip_pitch hip_roll hip_yaw knee ankle_pitch ankle_roll')
    torso=['torso_link','logo_link','head_link','pelvis','pelvis_contour_link','waist_yaw_link','waist_roll_link']
    A=[arm(s) for s in SIDES]
    L=[leg(s) for s in SIDES]
    return {
        'arm_trunk':(A[0]+A[1],torso),
        'arm_leg':(A[0]+A[1],L[0]+L[1]),
        'leg_leg':(L[0],L[1]),
        'knee_knee':([L[0][3]],[L[1][3]]),
        'arm_arm':(A[0],A[1]),
        'arm_head':(A[0]+A[1],['head_link']),
        'distal_leg_trunk':(L[0][3:]+L[1][3:],torso)}

def feature_record(A,B,i,dist,pt,qt,fa,fb):
    return dict(a=A.name,b=B.name,frame=int(i),clearance_m=float(dist),point_a_m=pt.tolist(),
                point_b_m=qt.tolist(),face_a=int(fa),face_b=int(fb))

def nearest_vertex(A,B,i):
    # Upper bound from actual vertices only.
    pb=B.world(B.v,i)
    d,ia=A.tree.query((pb-A.p[i])@A.R[i])
    ib=d.argmin();ii=ia[ib]
    fa=np.where(A.f==ii)[0][0];fb=np.where(B.f==ib)[0][0]
    return feature_record(A,B,i,d[ib],A.world(A.v[ii],i),pb[ib],fa,fb)

def frame_faces(A,B,i,n,D):
    """Faces capable of realizing a gap no greater than D along n."""
    va=A.v@(n@A.R[i])+n@A.p[i]
    vb=B.v@(n@B.R[i])+n@B.p[i]
    if vb.min()<=va.max():
        raise ValueError(f'Raw pieces lack strict separation in frame {i} for {A.name}, {B.name}')
    ia=np.where((va>=vb.min()-D-EPS)[A.f].any(axis=1))[0]
    ib=np.where((vb<=va.max()+D+EPS)[B.f].any(axis=1))[0]
    return ia,ib

def match_faces(A,B,i,ia,ib,D):
    best=None;calls=0
    if not len(ia) or not len(ib):return best,calls
    ta=A.world(A.v[A.f[ia]],i)
    tb=B.world(B.v[B.f[ib]],i)
    la=ta.min(axis=1);ha=ta.max(axis=1)
    lb=tb.min(axis=1);hb=tb.max(axis=1)
    # An AABB bound prevents evaluating the full Cartesian product.
    step=max(1,150000//len(ib))
    for j in range(0,len(ia),step):
        sl=slice(j,j+step)
        low=np.maximum(la[sl,None]-hb[None,:],lb[None,:]-ha[sl,None])
        ix,jx=np.where(sq(np.maximum(low,0.))<=D*D+EPS)
        ix+=j
        for h in range(0,len(ix),5000):
            sx=slice(h,h+5000)
            d,k,a,b=closest_pair(ta[ix[sx]],tb[jx[sx]])
            calls+=len(ix[sx])
            if d<D:
                D=d
                best=feature_record(A,B,i,d,a,b,ia[ix[h+k]],ib[jx[h+k]])
    return best,calls

def witnesses(m,d,A,B,ix):
    """Find a candidate separating axis. Its support is then validated on raw points."""
    pts=np.empty((len(ix),6))
    pos=d.geom_xpos;mat=d.geom_xmat
    for j,i in enumerate(ix):
        pos[A.gid]=A.go[i];pos[B.gid]=B.go[i]
        mat[A.gid]=A.gR[i];mat[B.gid]=B.gR[i]
        mj.mj_geomDistance(m,d,A.gid,B.gid,4.,pts[j])
    n=pts[:,3:]-pts[:,:3]
    delta=B.centers[ix]-A.centers[ix]
    n=np.where((dot(n,delta)<0)[:,None],-n,n)
    n=np.where((sq(n)>0)[:,None],n,delta)
    return n/np.linalg.norm(n,axis=1)[:,None]

def audit_group(history,pieces,label,verbose=False):
    m=history.model; data=mj.MjData(m)
    ga,gb=groups()[label]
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

def floor_distances(history,pieces):
    m=history.model
    ids=np.where(m.geom_type==mj.mjtGeom.mjGEOM_PLANE)[0]
    assert len(ids)>=2 and np.all(m.geom_bodyid[ids]==0)
    Q=np.empty((len(ids),9))
    for j,k in enumerate(ids):mj.mju_quat2Mat(Q[j],m.geom_quat[k])
    N=Q.reshape(-1,3,3)[:,:,2]
    b=dot(N,m.geom_pos[ids])
    out=[]
    targets=['head_link','torso_link']
    for side in SIDES:
        targets+=[side+'_'+k+'_link' for k in ['ankle_roll','ankle_pitch','knee','wrist_yaw','elbow']]
    for name in targets:
        part=pieces[name]
        heights=part.centers@N.T-b
        min_index=heights.argmin(axis=1)
        X=part.p@N.T-b
        ix=np.arange(history.nt)
        best=X[ix,min_index]-support(part.mesh,-part.direction(N[min_index],ix))
        # A tangent-plane lower bound using the full extent of every mesh.
        it,ip=np.where(heights-part.radius<=best.min()+EPS)
        scores=X[it,ip]-support(part.mesh,-part.direction(N[ip],it))
        j=scores.argmin();i,k=int(it[j]),int(ip[j])
        v=part.v@(N[k]@part.R[i])
        pt=part.world(part.v[v.argmin()],i)
        dist=float(pt@N[k]-b[k])
        assert abs(dist-scores[j])<1.e-8
        out.append(dict(a=name,b=m.geom(ids[k]).name,clearance_m=dist,frame=i,point_a_m=pt.tolist()))
    return out

def main(name,labels=None,verbose=True,check_floor=True):
    t=time.time()
    history,raw,r,out=broad_model(name)
    pieces={key:Piece(history,mesh) for key,mesh in raw.items()}
    out['self']={}
    for label in (labels or groups()):
        row=audit_group(history,pieces,label,verbose=verbose)
        out['self'][label]=row
        print(label,row['a'],row['b'],row['clearance_m'],row['post_support_plane'],row['triangle_queries'],round(time.time()-t,2),flush=True)
    if check_floor:out['mesh_to_ground']=floor_distances(history,pieces)
    out['elapsed_s']=time.time()-t
    if not labels and check_floor:
        (OUT/(name+'_self_stl.json')).write_text(json.dumps(out,indent=2),encoding='utf8')
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('trace')
    p.add_argument('--labels',nargs='*',choices=list(groups()))
    p.add_argument('--quiet',action='store_true')
    p.add_argument('--omit-floor',action='store_true')
    a=p.parse_args()
    main(a.trace,a.labels,not a.quiet,not a.omit_floor)
