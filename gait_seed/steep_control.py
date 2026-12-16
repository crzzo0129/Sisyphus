"""Additional body attitude and head clearance controls for severe transitions."""
import numpy as np
import mujoco as mj
from ramp import Controller,RampReference
from terrain import ry
from wbc import Et,FB

class TransitionPosture(RampReference):
    """Keep the trunk clear of a ball still climbing a steeper face ahead."""
    def __init__(self,*args,extension,**kwargs):
        self.ext=extension
        super().__init__(*args,**kwargs)
    def at(self,t):
        base,R,ball,feet,pads,rot,wf,wh=super().at(t)
        h=self.h if t==self.current_t else self.progress(self.station(self.travel(t)))
        taper=4.*h*(1.-h)
        R=R@ry(-taper*self.ext.trim_ang)
        base[0]-=taper*self.ext.trim_base
        return base,R,ball,feet,pads,rot,wf,wh

class HeadClearance(Controller):
    """One more linear acceleration inequality in the physical WBC.

    Adapted from the flat-ground independent palm test. This version projects
    the ball acceleration onto the local tangent basis and adds the known
    normal acceleration through the curve. A constraint on the current
    witness alone cannot certify future separation. Recorded trajectories
    are checked independently against the complete raw mesh.
    """
    def __init__(self,*args,extension,**kwargs):
        self.ext=extension
        super().__init__(*args,**kwargs)
        self.head=self.m.geom('shell_head_link').id
        self.stone=self.m.geom('ball').id
        self.head_body=self.m.geom_bodyid[self.head]
        self.witness=np.empty(6)
        self.cjac=np.empty((3,self.m.nv))
        self.cjdot=np.empty_like(self.cjac)
        self.state=None

    def action(self,d,t):
        self.state=d
        return super().action(d,t)

    def cost(self,A,b,w):
        if self.state is not None:
            self.clearance(self.state)
            self.state=None
        return super().cost(A,b,w)

    def clearance(self,d):
        omega=self.ext.head_guard
        margin=self.ext.head_margin
        m=self.m
        gap=mj.mj_geomDistance(m,d,self.head,self.stone,.2,self.witness)
        if gap>=.2:return
        point=self.witness[:3]
        x=d.qpos[36:39]
        v=d.qvel[35:38]
        e=(x-point)/np.linalg.norm(x-point)
        mj.mj_jac(m,d,self.cjac,None,point,self.head_body)
        mj.mj_jacDot(m,d,self.cjdot,None,point,self.head_body)
        T,n,an=self.rolling_frame(x,v)
        J=e@self.cjac[:,:35]
        speed=e@v-J@d.qvel[:35]
        bias=e@n*an-e@self.cjdot[:,:35]@d.qvel[:35]
        g=J@Et-e@T.T@FB
        h=bias+2.*omega*speed+omega**2*(gap-margin)
        self.le(g[None],np.array([h]))
