"""Independent replay and kinematic separation audit. All probes read the actual rollout."""
from scene import *
from sphere_contact import ground_report
import hashlib,itertools

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()

def inventory(m,geoms):
    def chain(id):
        c=[]
        while id>0:
            c.append(id)
            id=int(m.body_parentid[id])
        return c
    anc={m.geom(k).id:chain(m.body(v).id) for k,v in geoms.items()}
    pairs=[]
    for i,j in itertools.combinations(anc,2):
        a,b=anc[i],anc[j]
        n=next(a.index(k)+b.index(k) for k in a if k in b)
        if n>2:pairs.append((i,j))
    return np.array(pairs,int)

def batch(tab,m,d,A,cut=.012):
    C=d.geom_xpos+(A@m.geom_aabb[:,:3,None])[:,:,0]
    H=(np.abs(A)@m.geom_aabb[:,3:,None])[:,:,0]
    ii,jj=tab.T
    dist=np.max(np.abs(C[ii]-C[jj])-H[ii]-H[jj],axis=1)
    return np.flatnonzero(dist<cut)

def certify(name,skip=1,geometry=True,save=True,cut=.014):
    a=np.load(OUT/(name+'.npz'))
    task=Task(**json.loads(str(a['task'])))
    m,d,geoms=make_turn(task,True)
    fields=('t','qpos','qvel','ctrl')
    t,q,v,u=[a[k] for k in fields]
    digest0={k:digest(val) for k,val in zip(fields,(t,q,v,u))}
    assert len(t)==1+len(u)==len(q)==len(v)
    assert np.max(np.abs(np.diff(t)-task.dt))<1e-10
    assert np.array_equal(v[0],np.zeros(m.nv))
    d.qpos[:]=q[0];d.qvel[:]=v[0]
    pairs=inventory(m,geoms)
    gid=np.array([m.geom(k).id for k in geoms])
    names=[m.geom(i).name for i in range(m.ngeom)]
    footids=np.array([m.geom(side+'_foot').id for side in ('left','right')])
    ball=m.geom('ball').id
    floor=m.geom('floor').id
    pressure=a['pressure']
    p=np.zeros_like(pressure)
    cf=np.empty(6)
    mind=np.full(len(pairs),cut)
    when=np.zeros(len(mind))
    other=np.full(m.ngeom,.05)
    qerr=verr=0.
    ncon=np.zeros((len(u),2),int)
    ground=np.zeros((len(u),6))
    hip_min=np.inf
    any_ext=False
    for k in range(len(u)):
        d.ctrl[:]=u[k]
        mj.mj_step(m,d)
        qerr=max(qerr,np.max(np.abs(q[k+1]-d.qpos)))
        verr=max(verr,np.max(np.abs(v[k+1]-d.qvel)))
        if np.any(d.qfrc_applied) or np.any(d.xfrc_applied):any_ext=True
        for j,c in enumerate(d.contact):
            i,l=c.geom
            if (i==ball and l==floor) or (i==floor and l==ball):
                mj.mj_contactForce(m,d,j,cf)
                ground[k]+=cf
            if ball in (i,l) and floor not in (i,l):
                mj.mj_contactForce(m,d,j,cf)
                p[k,l if i==ball else i]+=max(cf[0],0.)
            if floor in (i,l) and (i in footids or l in footids):
                mj.mj_contactForce(m,d,j,cf)
                ncon[k,int(footids[1] in (i,l))]+=int(cf[0]>.1)
        if not geometry or k%skip:continue
        A=d.geom_xmat.reshape(-1,3,3)
        for idx in batch(pairs,m,d,A,cut):
            i,j=pairs[idx]
            sep=mj.mj_geomDistance(m,d,i,j,cut,None)
            if sep<mind[idx]:mind[idx]=sep;when[idx]=t[k]
        candidates=gid[np.linalg.norm(d.geom_xpos[gid]-d.geom_xpos[ball],axis=1)-m.geom_rbound[gid]<R+.05]
        for i in candidates:
            other[i]=min(other[i],mj.mj_geomDistance(m,d,i,ball,.05,None))
    clashes=sorted([(mind[l]*1000,names[i],names[j],when[l]) for l,(i,j) in enumerate(pairs) if mind[l]<cut])
    near=sorted([(other[i]*1000,names[i]) for i in gid if other[i]<.05])
    loaded=np.sum(p>.25,axis=1)
    hist={str(k):int(np.sum(loaded==k)) for k in sorted(set(loaded))}
    rep=dict(sha256=digest0,replay_max_q_err=qerr,replay_max_v_err=verr,replay_max_force_err=np.max(abs(p-pressure)),
             duration=t[-1],steps=len(u),external=any_ext,geometry=geometry,geometry_stride=skip,pairs=len(pairs),
             geometry_cut_mm=cut*1000,self_gaps_mm=clashes,ball_gaps_mm=near,loaded_patches_over_quarter_N=hist,
             sole_points_min=ncon.min(axis=0),both_feet_four_point_fraction=np.mean(ncon.min(axis=1)==4))
    rep['sphere_ground']=ground_report(name,task,m,q,v,ground,save)
    if save:dump(OUT/(name+'_verified.json'),rep)
    print(name,'q/v/F error',qerr,verr,rep['replay_max_force_err'],'both soles 4/4',rep['both_feet_four_point_fraction'],
          'min',rep['sole_points_min'],'self-gap',clashes[:5],flush=True)
    return rep

if __name__=='__main__':
    for name in sys.argv[1:]:certify(name)
