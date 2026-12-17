"""A streaming load estimate with one elbow channel or an elbow and a wrist."""
import numpy as np

class SparseStartup:
    def __init__(self,reference,kernel,coef,direction,indices):
        self.reference=np.asarray(reference,float)
        self.kernel=np.asarray(kernel,float)
        self.coef=np.asarray(coef,float)
        self.direction=np.asarray(direction,float)
        self.indices=np.asarray(indices,int)
        n=len(self.indices)
        if self.reference.shape!=(32,n) or self.kernel.shape!=(32,) or self.coef.shape!=(n,):
            raise ValueError('Inconsistent coefficient sizes')
        if self.direction.shape!=(3,) or abs(self.kernel.sum())>1e-12:raise ValueError('Unexpected contrast filter')
        self.reset()
    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:return cls(**dict(f))
    def reset(self):
        self.angles=np.zeros_like(self.reference)
        self.next=0
        self.load=None
        self.targets=None
    def observe(self,selected,step):
        if step==0:self.reset()
        if step!=self.next:raise RuntimeError('Missing or duplicated tick')
        self.next+=1
        if 0<step<=32:
            q=np.asarray(selected,dtype=float)
            if q.shape!=self.coef.shape or not np.isfinite(q).all():raise ValueError('Unexpected encoder vector')
            self.angles[step-1]=q
            if step==32:
                residual=(self.angles-self.reference)*1e3
                self.load=float((self.kernel@residual)@self.coef)
        return self.load
    def compensation(self,selected,step,maps):
        load=self.observe(selected,step)
        if step<32:return np.zeros(29)
        if step==32:self.targets=maps.changes(self.direction*load)
        return self.targets[step].copy()
