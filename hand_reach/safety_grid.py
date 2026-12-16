"""Whole-body controller with a knee extension acceleration bound."""
from load_ctrl import *
from wbc import E,Et,FB
class Safe(Pressure):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        # Give the solver a smaller planning envelope, leaving the actual
        # MJCF actuator and force limits entirely unchanged.
        if self.opt.head_guard>0.:
            self.head_geom=self.m.geom('shell_head_link').id
            self.ball_geom=self.m.geom('ball').id
            self.head_id=self.m.geom_bodyid[self.head_geom]
            self.head_witness=np.empty(6)
            self.hj=np.empty((3,self.m.nv))
            self.hjd=np.empty_like(self.hj)
            self.hr=np.empty_like(self.hj)
            self.hrd=np.empty_like(self.hj)
        if self.opt.arm_ratio<1.:
            self.tmin=self.tmin.copy()
            self.tmax=self.tmax.copy()
            self.tmin[15:]*=self.opt.arm_ratio
            self.tmax[15:]*=self.opt.arm_ratio
    def action(self,d,t):
        self.current=d
        self.apply_barrier=True
        return super().action(d,t)
    def head_barrier(self,d):
        # Linearize the shortest separation between the head collision hull
        # and the boulder. A material point on the actual head hull serves
        # as the instantaneous witness. The predicted ball has planar DOF.
        # Drop the positive normal-curvature term in the radial acceleration.
        # We still audit realized distances using the full 3D dynamics.
        op=self.opt; m=self.m
        w=op.head_guard
        separation=mj.mj_geomDistance(m,d,self.head_geom,self.ball_geom,.18,self.head_witness)
        if separation>=.18:return
        p=self.head_witness[:3]
        direction=d.qpos[36:39]-p
        direction/=np.linalg.norm(direction)
        mj.mj_jac(m,d,self.hj,self.hr,p,self.head_id)
        mj.mj_jacDot(m,d,self.hjd,self.hrd,p,self.head_id)
        J=direction@self.hj[:,:35]
        bias=direction@self.hjd[:,:35]@d.qvel[:35]
        approach=direction@d.qvel[35:38]-J@d.qvel[:35]
        G=J@Et-direction[:2]@FB
        rhs=-bias+2.*w*approach+w*w*(separation-op.head_min)
        self.le(G[None,:],np.array([rhs]))
    def cost(self,A,b,w):
        if self.apply_barrier:
            self.apply_barrier=False
            op=self.opt
            d=self.current
            if op.head_guard>0.:self.head_barrier(d)
            for dofs,wn,qmin in [([9,15],op.knee_guard,op.knee_min),
                                ([10,16],op.ankle_guard,self.m.jnt_range[5,0]+op.ankle_min)]:
                if wn<=0:continue
                v=d.qvel[dofs]
                q=d.qpos[[j+1 for j in dofs]]
                self.le(-E[dofs],2*wn*v+wn*wn*(q-qmin))
        super().cost(A,b,w)

def candidates(test):
    sc,g,k,o=read('ball','b7_5_75')
    if test=='knee':
        for n in (7,9):
            for mn,wn,h in itertools.product((.10,.23), (12.,24.),(1.,1.1)):
                yield f'n{n}q{round(mn*100)}w{int(wn)}h{round(h*100)}',sc,g,replace(k,follow_pos=h),Pad(count=n,knee_guard=wn,knee_min=mn)
    elif test=='kforce':
        for n in (7,9):
            for minN,h in itertools.product((15.,28.,45.),(.8,1.)):
                yield f'n{n}m{int(minN)}h{round(h*100)}',sc,g,replace(k,follow_pos=h),Pad(count=n,knee_guard=20.,knee_min=.23,min_N=minN)
    else:raise ValueError(test)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--duration',type=float,default=4.)
    ap.add_argument('--save',action='store_true')
    args=ap.parse_args()
    pool(args.name,candidates(args.name),args.duration,args.save,ctlcls=Safe)
