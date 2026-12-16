"""Radial-force inverse-stance initialization for Sisyphus.

Flat, parallel feet are a deliberate low-cost subset of the search space.  A
single normal body force through the sphere center balances its downslope
weight. The unique net ground wrench is split between the original foot
boxes. MuJoCo Jacobians and bias forces give actuator commands for this
rigid-limit equilibrium. This does not weld feet, head, pelvis or ball.
"""
from model import *
from scipy.optimize import least_squares, minimize
import argparse
import json

PEN = 0.0000

class Solver:
    def __init__(self,case:Case,active=None):
        self.case=case
        self.m,self.d,self.g=make(case,False)
        m,d=self.m,self.d
        self.dir=-1 if case.back else 1
        self.side=case.mode=="shoulder"
        self.active=active or ("left_shoulder_roll_link" if self.side else "torso_link")
        self.ref = m.geom(self.active).id
        self.ball = m.geom("ball").id
        self.balance_jac=np.zeros((3,m.nv))
        self.sole = [m.geom(s+"_foot").id for s in ("left","right")]
        self.all_geom = [(k,m.geom(k).id) for k in self.g if k!=self.active]
        self.near = [(k,i) for k,i in self.all_geom if not any(e in k for e in ["ankle","foot","hip","waist","pelvis","knee"])]
        self.base = np.zeros(35)
        self.base[5] = math.pi if case.back else 0.
        self.trg = np.full(22,0.)
        self.trg[:6] = [.50,.68,.36,0.,0.,.28]
        self.trg[6:13] = [.50,.65,0.,-.15,0.,.10,.0]
        if self.side:
            self.trg[:6] = [.52,.71,.38,-1.10,-.08,.05]
            self.trg[6:13] = [.42,.20,.0,.10,0.,.0,.0]
        if case.back:
            self.trg[:6]=[.35,.36,.42,0.,0.,-.23]
            self.trg[6:13]=[-.25,.42,.0,-.12,0.,.04,0.]
        self.trg[13:20]=self.trg[6:13] * np.array([1,-1,-1,1,-1,1,-1])
        if self.side:
            self.trg[13:20]=[-.35,-.32,.0,-.35,0.,.0,.0]
        self.trg[20:22]=[1.0 if self.side else .93, .06 if self.side else 0.]
        self.sigma=np.r_[[.20,.25,.35,.35,.15,.20],
                         [ .55,.27,.6,.50,.45,.4,.45]*2,[.20,.10]]
        self.ix=np.arange(22) if self.side else np.r_[0:3,5:13,20]
        self.bounds=np.vstack([[.05,.80],[.085,.51 if case.back else .850],[.035,1.65],
                              [-1.85,-.68],[-.38,.38],[-.48,.48],m.jnt_range[16:30]+[.035,-.035],
                              [.63,1.34],[-.19,.24]])
        self.bounds[7]=[.10,1.15]
        self.bounds[14]=[-1.15,.0]
        self.scale=1
        self.denom=1
        self._old=None

    def expand(self,z):
        x=self.trg.copy()
        x[self.ix]=z
        if not self.side:
            x[13:20]=x[6:13]*[1,-1,-1,1,-1,1,-1]
        return x

    def position(self,x):
        m,d=self.m,self.d
        r=self.dir
        q=self.base.copy()
        q[4]=r*x[0]
        q[6:12]=q[12:18]=[r*(x[1]-x[0])-x[2],0,0,x[2],-r*x[1],0]
        q[18:35]=x[3:20]
        q[2]=.72
        d.qpos[:]=pose(q,[*x[20:],R])
        mj.mj_kinematics(m,d)
        q[2] += .037-d.xpos[m.geom_bodyid[self.sole[0]],2]
        d.qpos[2]=q[2]
        mj.mj_fwdPosition(m,d)
        mj.mj_fwdVelocity(m,d)
        return q

    def evaluate(self,z,extended=False):
        m,d=self.m,self.d
        x=self.expand(z)
        q=self.position(x)
        fromto=np.zeros(6)
        gap=mj.mj_geomDistance(m,d,self.ref,self.ball,2.,fromto)
        p=fromto[:3]
        center=d.qpos[36:39]
        # A line through p and the ball center, projected to the sagittal plane.
        # A separate residual enforces p_y == center_y.
        h_gap=center[1]-p[1]
        ratio=(R-p[2])/max(.05,center[0]-p[0])
        grav=m.opt.gravity
        P=-self.case.mass*grav[0]
        Q=P*ratio
        F=np.array([-P,0,-Q])
        G=grav*m.body_subtreemass[1]
        com=d.subtree_com[1]
        FG=-F-G
        MG=-np.cross(p,F)-np.cross(com,G)
        xp,yp,yt=-MG[1]/FG[2],MG[0]/FG[2],-MG[2]/FG[0]
        u,v=d.geom_xpos[self.sole]
        dx=self.dir*(xp-u[0])
        normal_L=(yp-v[1])/(u[1]-v[1])
        tangent_L=(yt-v[1])/(u[1]-v[1])
        fl=FG*[tangent_L,0,normal_L]
        fr=FG-fl
        # External wrench -> generalized force.
        tau=d.qfrc_bias.copy()
        for point,force,gid in [(p,F,self.ref),(np.array([xp,u[1],0]),fl,self.sole[0]),
                                (np.array([xp,v[1],0]),fr,self.sole[1])]:
            mj.mj_jac(m,d,self.balance_jac,None,point,m.geom_bodyid[gid])
            tau -= self.balance_jac.T @ force
        t=tau[6:35]
        ctrl=q[6:35]+t/m.actuator_gainprm[:,0]
        cmd_margin=np.minimum(ctrl-m.actuator_ctrlrange[:,0],m.actuator_ctrlrange[:,1]-ctrl)
        tau_ratio=np.abs(t)/m.jnt_actfrcrange[1:30,1]
        margins=[MU_FOOT*fl[2]-abs(fl[0]),MU_FOOT*fr[2]-abs(fr[0])]
        gaps={k:float(mj.mj_geomDistance(m,d,i,self.ball,1.5,None)) for k,i in (self.all_geom if extended else self.near)}
        desired=lambda k: (0.0004 if k in ('left_shoulder_pitch_link','logo_link','left_shoulder_roll_link') else
                           .03 if k=='head_link' else .02 if k.endswith("palm") else .004)
        obj=[*(((x-self.trg)/self.sigma)[self.ix]),(dx+.016)/.035,
              (normal_L-.50)/.25,(tangent_L-.50)/.35,
              *(tau_ratio*.7), *(.65*np.maximum(.08-cmd_margin,0.)/.08)]
        # Distances/force margins use appropriate physical unit scales.
        eq=[gap/.001]
        if self.side:
            eq.append(h_gap/.001)
        ir=np.r_[(.072-abs(dx))/.001,(normal_L-.23)/.003,(.77-normal_L)/.003,
                 (np.array(margins)-8.)/.4,(cmd_margin-.03)/.003,
                 (.90-tau_ratio)/.005,
                 [(gaps[k]-desired(k))/.001 for k,i in self.near]]
        if not extended:
            return np.array(obj),np.array(eq),ir
        # Express nominal stance with center of the two foot boxes at (0,0,0).
        offset=.5*(u+v)
        offset[2]=0.
        qpos=d.qpos.copy()
        qpos[:3]-=offset
        qpos[36:39]-=offset
        qnames=[m.joint(i).name for i in range(1,30)]
        active_body=m.geom_bodyid[self.ref]
        local_contact=d.xmat[active_body].reshape(3,3).T@(p-d.xpos[active_body])
        zaxis=d.body("torso_link").xmat.reshape(3,3)[:,2]
        summary=dict(case=self.case.key,mode=self.case.mode,head=self.case.head,
                     slope_deg=self.case.slope,mass_kg=self.case.mass,radius_m=R,
                     robot_mass_kg=m.body_subtreemass[1],gravity=grav.copy(),
                     note="Incline frame. +x uphill, z outward. Original lumped torso inertia unchanged.",
                     qpos=qpos,qvel=np.zeros(m.nv),qpos_robot=qpos[:36],
                     ball_center=qpos[36:39],ctrl=ctrl.copy(),joint_names=qnames,
                     joint_angles=dict(zip(qnames,qpos[7:36])),joint_torques_Nm=t.copy(),
                     active_geom=self.active,active_link=m.body(active_body).name,
                     active_contact_local_m=local_contact,active_contact_m=p-offset,
                     active_gap_m=gap,active_y_error_m=h_gap,all_other_gaps_m=gaps,
                     ball_force_N=-F,ground_left_N=fl,ground_right_N=fr,
                     friction_margin_N=margins,cop_local_dx=dx,com=com-offset,
                     cop_m=np.array([xp,yp,0])-offset,
                     base_dynamics_residual=tau[:6],max_tau_fraction=float(tau_ratio.max()),
                     min_cmd_margin_rad=float(cmd_margin.min()),
                     highest_tau_joint=qnames[tau_ratio.argmax()],
                     lowest_margin_joint=qnames[cmd_margin.argmin()],
                     torso_from_gravity_deg=np.degrees(np.arctan2(zaxis[0],zaxis[2]))-self.case.slope,
                     torso_tilt_deg=np.degrees(np.arccos(zaxis@(-grav/9.81))),
                     stance_vector=x.copy(),
                     cost=float(np.dot(obj,obj)),
                     max_scaled_eq=np.max(np.abs(eq)),min_scaled_margin=np.min(ir))
        return summary

    def cost(self,z):
        obj,eq,ir=self.evaluate(z)
        return np.r_[obj,eq*self.scale,np.minimum(ir,0.)*self.scale]

    def solve(self,initial=None,iterations=100,verbose=False):
        y=(self.trg if initial is None else initial)[self.ix].copy()
        lo,hi=self.bounds[self.ix].T
        y=np.clip(y,lo+.0001,hi-.0001)
        for scale in (.35,6.,45.):
            self.scale=scale
            res=least_squares(self.cost,y,bounds=(lo,hi),max_nfev=iterations,
                              diff_step=1e-5,gtol=1e-6,ftol=1e-7,xtol=1e-7)
            y=res.x
            if verbose:
                s=self.evaluate(y,True)
                brief(s)
        return self.evaluate(y,True)

def _json(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    raise TypeError(repr(x))
def write_data(f,data):
    f.write_text(json.dumps(data,default=_json,ensure_ascii=False,indent=2),encoding="utf-8")
def brief(s):
    bad=sorted(s['all_other_gaps_m'].items(),key=lambda v:v[1])[:3]
    print(f"{s['case']}  cost {s['cost']:.3f}  scaled eq {s['max_scaled_eq']:.5f} margin {s['min_scaled_margin']:.4f}  "
          f"dx {1000*s['cop_local_dx']:.1f}mm  tmax {s['highest_tau_joint']} {s['max_tau_fraction']:.2f}  "
          f"cmd {s['lowest_margin_joint']} {s['min_cmd_margin_rad']:.3f}  "
          f"incl {s['torso_from_gravity_deg']:.1f} deg  "
          f"gap {s['active_gap_m']*1000:.3f}mm y {s['active_y_error_m']*1000:.3f}mm "
          f"near {[(k,round(1000*v,3)) for k,v in bad]}",flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',default='chest')
    ap.add_argument('--head',action='store_true')
    ap.add_argument('--slope',type=float,default=12.)
    ap.add_argument('--mass',type=float,default=30.)
    ap.add_argument('--n',type=int,default=100)
    ap.add_argument('--active')
    args=ap.parse_args()
    opt=Solver(Case(mode=args.mode,slope=args.slope,mass=args.mass,head=args.head),args.active)
    ans=opt.solve(iterations=args.n,verbose=True)
    print(ans['stance_vector'].round(4))
    print(ans['ball_force_N'],ans['ground_left_N'],ans['ground_right_N'])
    print(ans['base_dynamics_residual'])
    write_data(OUT/(opt.case.key+'.json'),ans)
