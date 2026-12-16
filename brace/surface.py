"""Triangle and primitive distance checks independent of convex-hull contacts."""
from model import *
import json
from functools import lru_cache
from scipy.spatial import cKDTree

@lru_cache(None)
def mesh_source():
    root=ET.parse(XML).getroot()
    files={m.get("name"):MESHDIR / Path(m.get('file')).name for m in root.findall("./asset/mesh")}
    out={}
    for b in root.iter('body'):
        for g in b.findall("geom"):
            k=g.get("mesh")
            if k is None or k in out:continue
            off=np.fromstring(g.get("pos","0 0 0"),sep=" ")
            Rg=matrix(np.fromstring(g.get("quat","1 0 0 0"),sep=" "))
            out[k]=(files[k],off,Rg,b.get("name"))
    return out

@lru_cache(None)
def tris(name):
    path,off,rot,_=mesh_source()[name]
    points=np.fromfile(path,dtype=[("n","<f4",3),("v","<f4",(3,3)),("a","<u2")],offset=84)["v"]
    return points.astype(float)@rot.T+off

@lru_cache(None)
def tree(name):
    t=tris(name)
    cent=t.mean(axis=1)
    radius=np.max(np.linalg.norm(t-cent[:,None],axis=2))
    return cKDTree(cent),float(radius)

def dot(a,b):return np.einsum("ij,ij->i",a,b)
def near(c,T):
    # Closest projection onto triangle interiors or one of the closed edges.
    v0,v1,v2=T[:,0],T[:,1],T[:,2]
    e,f,g=v1-v0,v2-v0,c-v0
    ee=dot(e,e);ff=dot(f,f);ef=dot(e,f)
    eg=dot(e,g);fg=dot(f,g)
    det=ee*ff-ef**2
    nondeg=det>1e-30
    det=np.where(nondeg,det,1)
    u=(eg*ff-fg*ef)/det
    v=(fg*ee-eg*ef)/det
    mask=(u>=0)&(v>=0)&(u+v<=1)&nondeg
    pp=[v0[mask]+u[mask,None]*e[mask]+v[mask,None]*f[mask]]
    for p,q in ((v0,v1),(v1,v2),(v2,v0)):
        diff=q-p
        alpha=np.clip(dot(c-p,diff)/np.maximum(dot(diff,diff),1e-30),0,1)
        pp.append(p+alpha[:,None]*diff)
    pts=np.concatenate(pp,axis=0)
    delta=pts-c
    d2=dot(delta,delta)
    i=np.argmin(d2)
    return math.sqrt(d2[i]),pts[i]

def nearest_triangle(name,c):
    tt=tris(name)
    kdt,rad=tree(name)
    # A triangle with center farther than closest reference distance + radius
    # cannot contain the closest point. The closest center is itself on a triangle.
    dist,idx=kdt.query(c)
    candidates=kdt.query_ball_point(c,dist+rad+1e-9)
    return near(c,tt[candidates])

def mesh_query(m,d,name,center=None):
    b=mesh_source()[name][3]
    idx=m.body(b).id
    offset=d.xpos[idx]
    Ry=d.xmat[idx].reshape(3,3)
    if center is None: center=d.qpos[36:39]
    c=Ry.T@(center-offset)
    dist,p=nearest_triangle(name,c)
    return dist-R,offset+Ry@p,p

if __name__=="__main__":
    models={}
    for file in sorted(OUT.glob("*deg_*kg.json")):
        r=json.loads(file.read_text())
        h=r['head']
        if h not in models:
            models[h]=make(Case(head=h),False)
        m,d,geoms=models[h]
        d.qpos[:]=r['qpos']
        mj.mj_forward(m,d)
        nm=r['active_geom']
        gap,p,pl=mesh_query(m,d,nm)
        others=[]
        for k,v in r["all_other_gaps_m"].items():
            if v<.04 and k in mesh_source():
                others.append((k,round(mesh_query(m,d,k)[0]*1000,3)))
        print(f"{file.stem} nominal {r['active_gap_m']*1e3:5.2f}mm actual {gap*1e3:5.2f}mm p={pl.round(4)} near {others[:3]}")
