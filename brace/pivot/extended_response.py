"""Additional joint targets for a positive startup load estimate. NumPy only."""
import numpy as np
from phase_response import pulse,smooth

def gate(t,left,right,ramp):
    return smooth((t-left)/ramp)*smooth((right-t)/ramp)

class ExtendedTargets:
    """Inputs are nominal commands with the shared yaw adjustment, gains and maps."""
    def __init__(self,nominal,gains,maps):
        self.u=nominal
        self.K=gains
        self.maps=maps
    def commands(self,estimate,settings=None):
        e=np.asarray(estimate)
        m=self.maps
        t=m.t
        raw=m.changes(e)
        load=e[0]+4.7*e[1]
        if load<=1.20:return self.u+raw
        front=smooth((load-1.20)/.20)
        rear=smooth((load-1.20)/.10)
        fd=np.einsum('i,ijk->jk',e[:2],m.dynamic)
        # Early rotation, followed by opposing stance reactions during handoff.
        target=self.u+(raw+.28*front*gate(t,10.34,23.80,.50)[:,None]*(fd-raw))
        a=pulse(t,30.90,1.47)[:,None]
        b=pulse(t,33.71,1.48)[:,None]
        z=gate(t,29.20,34.40,.68)[:,None]
        turn=front*6.*(a*m.balance[0])-front*5.*(a*m.balance[1])
        turn+=front*4.*(b*m.balance[0])+front*2.*(b*m.balance[1])
        turn-=front*4.*(z*self.K[:,:,35]*.001)
        # Bias the nominal sphere position seen by the feedback gains. Neither
        # the actual sphere state nor its velocity is assigned in this method.
        w=gate(t,43.12,48.60,.68)[:,None]
        march=.8*(.006*self.K[:,:,35]*w)-.75*(.006*self.K[:,:,36]*w)
        march[2245:2247,8]+=.8*.02
        march+=.22*fd*smooth((t-43.12)/.68)[:,None]
        march-=.0024*pulse(t,45.24,.16)[:,None]*self.K[:,:,35]
        result=(target+turn)+rear*march
        if not np.array_equal(result[:32],self.u[:32]):raise RuntimeError('Noncausal startup')
        return result

class ExtendedRuntime:
    """One call per 50 Hz control tick. Startup sensor consumes only joint angles."""
    def __init__(self,observer,policy):
        self.sensor=observer
        self.policy=policy
        self.next_step=0
        self.target=policy.u
    def command(self,angles,i):
        if i==0:
            self.sensor.reset()
            self.next_step=0
            self.target=self.policy.u
        if i!=self.next_step:raise RuntimeError('Missing or repeated tick')
        self.next_step+=1
        if 0<i<=32:self.sensor.observe(angles)
        if i==32:self.target=self.policy.commands(self.sensor.estimate)
        return self.target[i].copy()
