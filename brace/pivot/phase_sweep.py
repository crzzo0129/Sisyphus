"""Ablations on the same target pose profile and paired initial conditions."""
from adapt_motion import *
from phase_response import PhaseMap,PhaseRuntime,step_targets,smooth
from online_load import StartupLoad

def make_map(base,response,linear):
    jac=linear.copy()
    jac*=smooth((np.arange(base.N)-32)/13.)[None,:,None]
    return PhaseMap(response.force,response.balance,jac,base.K[:,:,36],base.tim)

def held_out():
    # Uniformly spaced marginal bins, independent permutations per dimension.
    # Fixed before testing the staged controller. Keep all 24 conditions.
    rng=np.random.default_rng(190217)
    n=24
    bins=np.stack([rng.permutation(n) for _ in range(3)],axis=1)
    return ((bins+rng.uniform(size=(n,3)))*2./n-1.)*[.90,.19,3.5]

def difficult():
    return [(1.,0.,0.),(0.,.25,0.),(.5,.1,-2.),(.75,0.,0.),(0.,.16,0.),(.5,0.,0.),
            (0.,.5,0.),(0.,-.5,0.),(.80,.135,1.),(.4,.16,1.),(-.7,-.105,1.),(1.,.15,-1.)]

class PhaseTargets:
    def __init__(self,s,maps):
        self.s=s
        self.maps=maps
    def commands(self,estimate,settings=None):
        return self.s.u+self.maps.changes(estimate)

def setup_variant(system,key,maps=None):
    base,sv,obs,rsp=system
    s=copy.copy(base);s.u=step_targets(base.u)
    if key=='phase':
        if maps is None:raise ValueError('Supply offline map')
        targets=PhaseTargets(s,maps)
    elif key in ('fixed','static'):
        targets=Response(s,rsp.force,rsp.balance)
    else:raise ValueError(key)
    return s,sv,obs,targets

def run_variant(system,key,tag,cases,maps=None,noise=0.,full=True):
    args=setup_variant(system,key,maps)
    settings=('phase',) if key=='phase' else (1.,.67,8.,10.)
    return batch(*args,conditions=cases,tag=tag,params=settings,enabled=key!='fixed',full=full,noise=noise)
