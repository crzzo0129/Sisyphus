"""Small transient shoulder commands for clearance. No pose or collision edits."""
from turn_control import *

def pulse(t,center,width):
    z=(t-center)/width
    return np.where(np.abs(z)<1.,np.cos(z*np.pi*.5)**2,0.)

def adjust(policy,left=True,right=.045,walking_left=0.):
    # Wrist clearance at palm release and palm clearance during the pivot.
    if left:
        arc=pulse(policy.tim,15.22,.64)
        policy.u[:,15]-=.018*arc
        policy.u[:,16]+=.022*arc+.022*pulse(policy.tim,23.,2.24)
    # Give the right hand more room once both feet have pivoted twice.
    k=policy.cuts[-2]
    t=np.arange(policy.N-k)*policy.step
    policy.u[k:,23]-=right*smooth((t-.02)/(.78-.02))
    if walking_left:policy.u[k:,16]+=walking_left*smooth((t-.02)/(.78-.02))
    return policy
