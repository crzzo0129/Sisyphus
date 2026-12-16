"""One pre-scheduled decision using *past* torque measurements.

The supervisor has no mass or sphere-state inputs. The low-level actor may
still use privileged state. The limit fraction is a design target rather than
a temperature estimate or a measured hardware derating curve.
"""
from collections import deque
import numpy as np

class ShoulderWindow:
    def __init__(self,env,fraction=.5):
        if not env.cfg.alternate or env.n!=1 or env.cfg.start_phase!=0:
            raise ValueError('requires a paired native transfer, starting at rest')
        self.tick=env.choice_deadline-3
        self.size=round(2*env.cfg.period/.02)
        if not 0.<fraction<1. or self.tick<self.size:raise ValueError('bad timing or threshold')
        self.fraction=float(fraction)
        m=env.eng.m
        ids=[m.joint(side+'_shoulder_'+axis+'_joint').id for side in ['left','right'] for axis in ['pitch','roll','yaw']]
        self.dofs=m.jnt_dofadr[ids].copy()
        self.limits=m.jnt_actfrcrange[ids,1].copy()
        self.history=deque(maxlen=self.size)
        self.choice=None
        self.trace=[]
    def observe(self,env,change=True):
        # This reads the most recently completed control interval, before
        # observation and computation of the next action.
        k=int(env.phase.item())
        if k==0 or k>self.tick:return
        tau=env.eng.d.qfrc_actuator[self.dofs].copy()
        self.history.append(tau)
        if len(self.history)!=self.size:return
        rms=np.sqrt(np.square(np.asarray(self.history)).mean(0))
        score=float((rms/self.limits).max())
        self.trace.append((k,score))
        if k==self.tick:
            other=bool(score<self.fraction)
            if change:env.choose(other)
            self.choice=dict(tick=k,seconds=k*.02,window_s=self.size*.02,threshold=self.fraction,
                 max_fraction=score,rms_Nm=rms.tolist(),branch=int(other),
                 mode='hands' if other else 'transfer',applied=bool(change))
    def summary(self):
        return self.choice
