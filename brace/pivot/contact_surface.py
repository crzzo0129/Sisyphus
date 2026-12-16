"""Independent STL-to-sphere check for all loaded original mesh pairs."""
from scene import *

def check(name,skip=1):
    with np.load(OUT/(name+'.npz')) as a:
        t,q,p,names=a['t'],a['qpos'],a['pressure'],a['names']
        task=Task(**json.loads(str(a['task'])))
    s=Scene(task)
    ids=[i for i in range(len(names)) if names[i] in mesh_source() and max(p[:,i])>0.]
    nameset=[names[i] for i in ids]
    out={}
    for i in ids:
        gid=names[i]
        arr=[]
        for k in np.flatnonzero(p[:,i]>0.)[::skip]:
            d=s.forward(q[k])
            g1,cp,pl=mesh_query(s.m,d,gid)
            g0,p0,n=s.closest(i)
            arr.append(np.r_[t[k],p[k,i],1e3*g0,1e3*g1,1e3*np.linalg.norm(cp-p0),1e3*pl])
        arr=np.array(arr)
        out[gid]=dict(n=len(arr),mean_N=arr[:,1].mean(),min_stl_mm=arr[:,3].min(),max_stl_mm=arr[:,3].max(),
            q95_stl_mm=np.quantile(arr[:,3],.95),max_offset_mm=max(arr[:,3]-arr[:,2]),
            point_diff_max_mm=arr[:,4].max(),stl_contact_fraction=np.mean(arr[:,3]<=0.),max_local_xyz=arr[:,5:].max(axis=0),
            min_local_xyz=arr[:,5:].min(axis=0))
        print(gid,'n',len(arr),'hull,stl,offset mm',np.round(arr[:,2:5].min(axis=0),3),
              np.round(arr[:,2:5].max(axis=0),3),'actual contact',round(out[gid]['stl_contact_fraction'],3),flush=True)
        np.save(OUT/(name+'_'+gid+'_contact.npy'),arr)
    dump(OUT/(name+'_mesh.json'),dict(stride=skip,summary=out))
    return out
if __name__=='__main__':
    check(sys.argv[1],*(int(i) for i in sys.argv[2:]))
