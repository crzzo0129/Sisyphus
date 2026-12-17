"""A one-scalar ablation of the separate mass and incline observer."""
from phase_sweep import setup_variant,batch
from load_observer import design,regress
import numpy as np

def direction(labels):
    # Use the original 24 calibration cases only. The transverse coefficient
    # is zero because the compensation law ignores the initial lateral estimate.
    Y=np.asarray(labels)[:,:2]
    load=Y@np.array([1.,4.7])
    v=load@Y/(load@load)
    if abs(v[0]+4.7*v[1]-1.)>1e-12:raise ValueError('Decomposition error')
    return np.r_[v,0.]

class ScalarLoad:
    def __init__(self,observer):
        self.reference=observer.reference
        self.k=observer.K[:,0]+4.7*observer.K[:,1]
        self.direction=direction(design())
    def predict(self,angles):
        angles=np.asarray(angles)
        if angles.shape!=(32,29):raise ValueError('Supply the same 32 encoder vectors')
        scalar=((angles-self.reference).reshape(-1)*1000.)@self.k
        return self.direction*scalar

def run_scalar(system,maps,tag,cases):
    b,sv,obs,targets=setup_variant(system,'phase',maps)
    single=ScalarLoad(obs)
    print('mass and incline per unit effective load',single.direction[:2],flush=True)
    return batch(b,sv,single,targets,conditions=cases,enabled=True,full=True,tag=tag,params=('scalar',))
