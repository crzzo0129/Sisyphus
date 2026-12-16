"""Independent lower-envelope audit of unmodified binary G1 STL surfaces.

Use physical qpos at every saved physics tick. Mesh poses come from each body
and original XML transforms, without using convex distances for final values.
Point-sphere distances are exact for the sampled frames. For disjoint raw
mesh pairs the broad phase uses separating support planes. Adjacent joints and
their shared hardware are deliberately excluded.
"""
from pathlib import Path
import argparse,json,time,hashlib
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree,ConvexHull
from scene import mj,ET,XML,MESHES,OUT,SIDES
from ramp_review import model_for

STLTYPE=np.dtype([('normal','<f4',(3,)),('xyz','<f4',(3,3)),('attr','<u2')])
EPS=3.e-12
def dot(a,b):return np.einsum('...i,...i->...',a,b)
def sq(a):return dot(a,a)
def div(a,b):return np.divide(a,b,out=np.zeros(np.broadcast_shapes(a.shape,b.shape)),where=b>0.)

def point_triangle(P,T):
    """Exact triangle projection using the three boundary edges and interior."""
    a,b,c=T[...,0,:],T[...,1,:],T[...,2,:]
    u=b-a; v=c-a; n=np.cross(u,v)
    denom=sq(n)
    # Oriented areas avoid roundoff from differences between Gram entries.
    r=div(dot(np.cross(P-a,v),n),denom)
    s=div(dot(np.cross(u,P-a),n),denom)
    Q=a+r[...,None]*u+s[...,None]*v
    D=np.where((denom>0)&(r>=0.)&(s>=0.)&(r+s<=1.),sq(Q-P),np.inf)
    for x,y in ((a,b),(b,c),(c,a)):
        d=y-x
        t=div(dot(P-x,d),sq(d)).clip(0.,1.)
        point=x+t[...,None]*d
        d2=sq(P-point)
        Q=np.where((d2<D)[...,None],point,Q)
        D=np.minimum(D,d2)
    return D,Q

@dataclass
class Raw:
    name:str
    gid:int
    bid:int
    path:Path
    digest:str
    v:np.ndarray
    f:np.ndarray
    tri:np.ndarray
    mesh_error:float
    def hull(self):
        if not hasattr(self,'h'):
            self.h=self.v[ConvexHull(self.v).vertices]
        return self.h

def read_mesh(m,name,geo,asset):
    gid=m.geom('shell_'+name).id
    bid=int(m.geom_bodyid[gid])
    path=MESHES/Path(asset.get('file')).name
    block=path.read_bytes()
    count=int.from_bytes(block[80:84],'little')
    assert len(block)==84+count*50
    raw=np.frombuffer(block,STLTYPE,count=count,offset=84)['xyz'].astype(float)
    assert np.all(np.isfinite(raw))
    assert all(k not in asset.attrib for k in ('refquat','refpos'))
    assert all(k not in geo.attrib for k in ('euler','axisangle','xyaxes','zaxis'))
    scale=np.fromstring(asset.get('scale','1 1 1'),sep=' ')
    shift=np.fromstring(geo.get('pos','0 0 0'),sep=' ')
    r=np.empty(9)
    mj.mju_quat2Mat(r,np.fromstring(geo.get('quat','1 0 0 0'),sep=' '))
    raw=(raw*scale)@r.reshape(3,3).T+shift
    v,f=np.unique(raw.reshape(-1,3),axis=0,return_inverse=True)
    f=f.reshape(-1,3)
    mid=m.geom_dataid[gid]
    # Check raw transform against the float32 geometry used by MuJoCo.
    n=m.mesh_vertnum[mid]; j=m.mesh_vertadr[mid]
    mj.mju_quat2Mat(r,m.geom_quat[gid])
    compiled=m.mesh_vert[j:j+n]@r.reshape(3,3).T+m.geom_pos[gid]
    kd1=cKDTree(compiled);kd2=cKDTree(v)
    delta=max(kd1.query(v)[0].max(),kd2.query(compiled)[0].max())
    assert delta<1.e-6,(name,delta)
    assert m.mesh_facenum[mid]==len(raw),(name,len(raw),m.mesh_facenum[mid])
    return Raw(name,gid,bid,path,hashlib.sha256(block).hexdigest(),v,f,raw,float(delta))

def source_pieces(m):
    src=ET.parse(XML)
    assets={g.get('name'):g for g in src.findall('.//asset/mesh')}
    geoms={g.get('mesh'):g for g in src.findall('.//geom[@mesh]') if g.get('class')!='collision'}
    pieces={}
    for i in range(m.ngeom):
        if m.geom(i).name.startswith('shell_'):
            name=m.geom(i).name[len('shell_'):]
            pieces[name]=read_mesh(m,name,geoms[name],assets[name])
    assert len(pieces)>=30
    return pieces

class History:
    def __init__(self,model,qpos):
        self.model=model
        self.qpos=qpos
        self.nt=len(qpos)
        self.ball=qpos[:,36:39]
        self.p=np.empty((self.nt,model.nbody,3))
        self.r=np.empty((self.nt,model.nbody,3,3))
        data=mj.MjData(model)
        for it,x in enumerate(qpos):
            data.qpos[:]=x
            mj.mj_kinematics(model,data)
            self.p[it]=data.xpos;self.r[it]=data.xmat.reshape(-1,3,3)
    def to_local(self,X,bid):return np.einsum('ni,nij->nj',X-self.p[:,bid],self.r[:,bid])
    def point(self,X,bid,i):return self.p[i,bid]+X@self.r[i,bid].T

def sphere(piece,history,radius):
    """Global minimum to the whole sequence, retaining all possible faces.

    For the closest triangle point Q and an enclosing ball (C,r) of its three
    vertices, some vertex V with positive barycentric weight satisfies
    |P-V|^2 <= |P-Q|^2 + r^2. This follows by averaging squared distances,
    since the weighted variance of the vertices about Q is at most r^2.
    This bound holds even for an edge/vertex or a degenerate triangle.
    """
    points=history.to_local(history.ball,piece.bid)
    tree=cKDTree(points)
    D,I=tree.query(piece.v)
    vi=D.argmin();best2=float(D[vi]**2)
    frame=int(I[vi]);Q=piece.v[vi].copy()
    tri=piece.tri
    center=tri.mean(axis=1)
    r2=sq(tri-center[:,None,:]).max(axis=1)
    tri_i,idx=np.where(np.square(D[piece.f])<=best2+r2[:,None]+EPS)
    count=0;batch=64
    bestface=-1
    for head in range(0,len(idx),batch):
        ti=tri_i[head:head+batch];ix=idx[head:head+batch]
        lists=tree.query_ball_point(tri[ti,ix],np.sqrt(best2+r2[ti]+EPS))
        sizes=np.fromiter(map(len,lists),dtype=int)
        if sizes.sum()==0:continue
        ij=np.concatenate(lists,dtype=np.int64,casting='unsafe')+np.repeat(ti,sizes)*len(points)
        pair=np.unique(ij);frames=pair%len(points);faces=pair//len(points)
        # A lightweight AABB check avoids large point/triangle batches.
        mn=tri[faces].min(axis=1);mx=tri[faces].max(axis=1);X=points[frames]
        keep=sq(np.maximum(0.,np.maximum(mn-X,X-mx)))<=best2+EPS
        frames=frames[keep];faces=faces[keep];count+=len(frames)
        for j in range(0,len(frames),30000):
            sl=slice(j,j+30000)
            d,q=point_triangle(points[frames[sl]],tri[faces[sl]])
            k=int(d.argmin())
            if d[k]<best2:
                best2=float(d[k]);Q=q[k].copy();frame=int(frames[j+k]);bestface=int(faces[j+k])
    if bestface==-1:bestface=int(np.where(piece.f==vi)[0][0])
    p=history.point(Q,piece.bid,frame)
    b=history.ball[frame]
    y=b+(p-b)*(radius/np.sqrt(best2))
    return dict(a=piece.name,b='sphere',frame=frame,face=bestface,clearance_m=float(np.sqrt(best2)-radius),
                point_a_m=p.tolist(),point_b_m=y.tolist(),triangle_queries=count)

def broad_model(name):
    m,cfg,surface,meta=model_for(name)
    arr=np.load(OUT/(name+'.npz'))
    q=arr['qpos']
    history=History(m,q)
    pieces=source_pieces(m)
    stat=dict(trace=name,dt_s=float(m.opt.timestep),frames=len(q),
              qpos_sha256=hashlib.sha256(q.tobytes()).hexdigest(),
              raw_stl_count=len(pieces),raw_triangle_count=sum(len(x.tri) for x in pieces.values()),
              max_compiled_vertex_error_m=max(x.mesh_error for x in pieces.values()),
              raw_stl_sha256={n:x.digest for n,x in pieces.items()})
    return history,pieces,cfg.R,stat

def sphere_all(name,verbose=True):
    t=time.time()
    history,pieces,r,stat=broad_model(name)
    rows=[]
    for piece in pieces.values():
        row=sphere(piece,history,r)
        rows.append(row)
        if verbose:print(piece.name,round(row['clearance_m']*1000,4),row['frame'],row['triangle_queries'],round(time.time()-t,3),flush=True)
    stat['sphere_clearance_m']=min(row['clearance_m'] for row in rows)
    stat['sphere_to_mesh']=rows
    stat['cpu_wall_s']=time.time()-t
    (OUT/(name+'_sphere_stl.json')).write_text(json.dumps(stat,indent=2),encoding='utf8')
    return stat

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('trace')
    args=p.parse_args()
    sphere_all(args.trace)
