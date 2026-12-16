"""Elliptic cone normal loads from every substep of MuJoCo Warp."""
import warp as wp
import mujoco as mj
from .pressure import label_map

@wp.kernel
def _gather(n:wp.array(dtype=wp.int32), gid:wp.array(dtype=wp.vec2i),
            wid:wp.array(dtype=wp.int32), address:wp.array2d(dtype=wp.int32),
            constraint:wp.array2d(dtype=wp.float32), labels:wp.array(dtype=wp.int32),
            stone:int, sub:int, out:wp.array3d(dtype=wp.float32)):
    i=wp.tid()
    if i>=n[0]:return
    a=address[i,0]
    if a<0 or a>=constraint.shape[1]:return
    g=gid[i]
    if g[0]!=stone and g[1]!=stone:return
    other=wp.where(g[0]==stone,g[1],g[0])
    if other<0:return
    label=labels[other]
    if label<0:return
    w=wid[i]
    wp.atomic_add(out,w,sub,label,wp.max(0.,constraint[w,a]))

class WarpGauge:
    def __init__(self,e):
        assert e.m.opt.cone==mj.mjtCone.mjCONE_ELLIPTIC
        self.labels=wp.array(label_map(e.m),dtype=wp.int32)
        self.out=wp.zeros((e.n,e.dec,22),dtype=wp.float32)
        self.force=wp.to_torch(self.out)
        c=e.d.contact
        self.args=[e.d.nacon,c.geom,c.worldid,c.efc_address,e.d.efc.force,self.labels,e.m.geom('stone').id]
        self.n=c.worldid.shape[0]
    def sense(self,k):
        wp.launch(_gather,dim=self.n,inputs=self.args+[k,self.out])
