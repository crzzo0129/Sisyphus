"""Gain-scheduled position corrections for the full-state turn baseline."""
from pathlib import Path
import hashlib
import numpy as np
import torch

def rotate(q,v):
    z=q[:,1:]
    a=torch.linalg.cross(z,v,dim=-1)
    return v+2.*(q[:,:1]*a+torch.linalg.cross(z,a,dim=-1))

def offset(q,v,r,w):
    # Log of conjugate(reference) * live root, with quaternion sign handled.
    a,x=r[:,3:4],r[:,4:7]
    b,y=q[:,3:4],q[:,4:7]
    s=a*b+(x*y).sum(-1,keepdim=True)
    d=a*y-b*x-torch.linalg.cross(x,y,dim=-1)
    n=d.norm(dim=-1,keepdim=True).clamp_min(1.e-8)
    rot=d*(2.*s.sign()*torch.atan2(n,s.abs())/n)
    vel=rotate(q[:,39:],v[:,38:])-rotate(r[:,39:],w[:,38:])
    return torch.cat((q[:,:3]-r[:,:3],rot,q[:,7:39]-r[:,7:39],torch.zeros_like(rot),
                      v[:,:38]-w[:,:38],vel),1)

class Stabilizer:
    def __init__(self,task):
        c=task.cfg
        if c.alternate or not task.sc.pivot or c.inputs!='full':raise ValueError('Turn feedback needs a single full-state pivot')
        fn=Path(__file__).with_name('gain_'+c.motion+'.npz')
        src=fn.with_name('cycle_'+c.motion+'.json')
        with np.load(fn) as z:
            assert str(z['source'])==hashlib.sha256(src.read_bytes()).hexdigest()
            self.K=task.arr(c.balance_gain*z['K']+c.servo_gain*z['D'])
        assert self.K.shape==(task.frames,29,82)
    def correction(self,i,q,v,r,w):
        err=offset(q.float(),v.float(),r,w)
        return -torch.bmm(self.K[i],err.unsqueeze(-1)).squeeze(-1)
