"""Elliptic cone normal loads from every substep of MuJoCo Warp."""
import warp as wp
import mujoco as mj
from .pressure import label_map

@wp.kernel
def _gather(n:wp.array(dtype=wp.int32), gid:wp.array(dtype=wp.vec2i),
            wid:wp.array(dtype=wp.int32), address:wp.array2d(dtype=wp.int32),
            constraint:wp.array2d(dtype=wp.float32), labels:wp.array(dtype=wp.int32),
            stone:int, lf:int, rf:int, vel:wp.array2d(dtype=wp.float32),
            sub:int, out:wp.array3d(dtype=wp.float32)):
    i=wp.tid()
    if i>=n[0]:return
    a=address[i,0]
    if a<0 or a>=constraint.shape[1]:return
    g=gid[i]
    w=wid[i]
    normal=wp.max(0.,constraint[w,a])
    if g[0]<0 or g[1]<0:return
    if labels[g[0]]==-1 or labels[g[1]]==-1:
        foot=wp.where(labels[g[0]]==-1,g[1],g[0])
        if foot!=lf and foot!=rf:return
        j=wp.where(foot==lf,22,23)
        wp.atomic_add(out,w,sub,j,normal)
        # Approach power, evaluated at the normal constraint row before
        # integration. Use only positive closing speeds; no signed cancellation.
        wp.atomic_add(out,w,sub,j+5,normal*wp.max(0.,-vel[w,a]))
        k1=address[i,1]
        k2=address[i,2]
        if k1>=0 and k2>=0 and k1<vel.shape[1] and k2<vel.shape[1]:
            speed=wp.sqrt(vel[w,k1]*vel[w,k1]+vel[w,k2]*vel[w,k2])
            wp.atomic_add(out,w,sub,j+2,normal*speed)
        return
    if g[0]!=stone and g[1]!=stone:return
    other=wp.where(g[0]==stone,g[1],g[0])
    if other<0:return
    label=labels[other]
    if label<0:return
    wp.atomic_add(out,w,sub,label,normal)
    if label<18:
        row1=address[i,1]
        row2=address[i,2]
        if row1>=0 and row2>=0 and row1<vel.shape[1] and row2<vel.shape[1]:
            vpad=wp.sqrt(vel[w,row1]*vel[w,row1]+vel[w,row2]*vel[w,row2])
            wp.atomic_add(out,w,sub,26,normal*vpad)

class WarpGauge:
    def __init__(self,e):
        assert e.m.opt.cone==mj.mjtCone.mjCONE_ELLIPTIC
        self.labels=wp.array(label_map(e.m),dtype=wp.int32)
        self.out=wp.zeros((e.n,e.dec,29),dtype=wp.float32)
        self.force=wp.to_torch(self.out)
        c=e.d.contact
        self.args=[e.d.nacon,c.geom,c.worldid,c.efc_address,e.d.efc.force,self.labels,e.m.geom('stone').id,
                   e.m.geom('left_foot').id,e.m.geom('right_foot').id,e.d.efc.vel]
        self.n=c.worldid.shape[0]
    def sense(self,k):
        wp.launch(_gather,dim=self.n,inputs=self.args+[k,self.out])
