"""Bound the QP's planned stance load while a foot is still landing.

At the first positive gait weighting the original inverse dynamics can
instantly plan around 200 N on a foot that has not made physical contact.
Restrict the early load ramp. The actual contact law and geometry stay fixed.
"""
from dataclasses import dataclass,replace
import math
import numpy as np
from wbc import FEET

@dataclass(frozen=True)
class Transfer:
    offset_N:float=18.
    gain_N:float=6400.
    exponent:float=.5
    start:float=.80
    incoming_only:bool=True

def candidates_touch():
    c=Transfer()
    return [c,replace(c,gain_N=3500.),replace(c,gain_N=10000.,offset_N=45.),
            replace(c,gain_N=2600.,offset_N=5.),replace(c,gain_N=3500.,incoming_only=False),
            replace(c,gain_N=8000.,offset_N=90.),replace(c,gain_N=4400.,offset_N=55.),
            replace(c,gain_N=1000.,offset_N=30.,exponent=.33),
            replace(c,gain_N=3200.,offset_N=80.)]

class Touchdown:
    def __init__(self,sim,opt):
        self.sim=sim;self.opt=opt
        self.sample=sim.ref.sample
        sim.ref.sample=self.cap
    def cap(self,t):
        x,v,a=self.sample(t)
        cfg=self.opt
        if self.sim.ref.flat>=cfg.start:
            wf=x[-2]
            for i in range(2):
                if wf[i]<=1.e-6 or wf[i]>.09:continue
                if cfg.incoming_only and v[-2][i]<0.:continue
                maximum=cfg.offset_N+cfg.gain_N*wf[i]**cfg.exponent
                if maximum<520.:
                    self.sim.ctl.le(FEET[i][2:3],np.array([maximum]))
        return x,v,a
