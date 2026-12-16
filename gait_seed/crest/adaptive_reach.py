"""Cap the swing-hand pursuit during approach and stop following after release."""
from deck_feedback import LimitReach
import numpy as np

class AdaptiveReach(LimitReach):
    def __init__(self,sim,land,mode):
        super().__init__(sim)
        self.land=land;self.mode=mode
        self.offset=None
    def target(self,t):
        r=self.opt
        dt=t-self.land.brake+self.land.opt.lead
        if dt<0. or self.mode==0:return super().target(t)
        x,v,a=self.sample(t)
        if self.mode==1:return x,v,a
        if self.offset is None:
            lag=self.sim.est.qpos[36]-x[2][0]
            self.offset=min(r.cap_m,max(-.01,lag))
        if self.mode==2 or self.mode==3:
            duration=.28 if self.mode==2 else .55
            u=min(1.,dt/duration)
            z=self.offset
            x[4][:,0]+=z*(1.-u**3*(10.+u*(6.*u-15.)))
            v[4][:,0]-=z*30.*u*u*(1.-u)**2/duration
            a[4][:,0]-=z*60.*u*(1.-u)*(1.-2.*u)/duration**2
        elif self.mode==4:
            lag=self.sim.est.qpos[36]-x[2][0]
            x[4][:,0]-=min(.03,max(lag-r.cap_m,0.))
        else:raise ValueError('Unknown recovery mode.')
        return x,v,a
