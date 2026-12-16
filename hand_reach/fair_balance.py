"""Static rear-palm load check in a terminal-grade reference pose.

This diagnostic does not drive the simulation. In a constant-velocity frame,
symmetric double support, no acceleration and continuous sliding, ideal point
forces on the two nominal palm sites give the required sole center of pressure
and corresponding joint moments. The no-shear line is a counterfactual bound.
The robot can evade these assumptions in motion; no infeasibility proof.
"""
import numpy as np
import argparse
import fair_push as F
from fair_custom import EXTRA
from fair_summary import write_csv
from ik import IK
C=F.C
mj=C.mj

def inspect(w,tag,spec,mu):
    local,p,_=F.design(w.r,w.o,'hands',spec,w.gate,w.xml)
    m=local.m;ik=IK(m);cfg=local.ctl.cfg
    center,_,ball,feet,_,_,_,_=local.ref.at(F.DURATION)
    xx=feet[:,0].mean()
    x=center[0]-xx;dist=ball[0]-center[0]
    # A nominal centered stop with the final torso and fore-aft hand spacing.
    q,err=ik.init(x=x,h=p.pz,ang=p.ang,waist=p.waist,bx=dist,fy=local.ref.g.fy,
                  py=p.hy,pz=p.hz,xpre=.00022,zpre=.0001,bpre=.00035)
    d=ik.d;R=cfg.R
    j=m.body('pelvis').id
    cm=d.subtree_com[j].copy()
    mass=m.body_subtreemass[j]
    gv=m.opt.gravity.copy()
    point=d.site('left_palm').xpos
    ctr=d.qpos[36:39]
    # Unit force on the palm. The rotating sphere moves up its rear face.
    n=(point-ctr)/np.linalg.norm(point-ctr)
    t=np.array([n[2],0.,-n[0]])
    t/=np.linalg.norm(t)
    unit=n+t*mu
    r=(point-ctr)/R
    lever=-((1.+r[2])*unit[0]-r[0]*unit[2]+cfg.rolling/R*unit[2])
    fn=-cfg.mass*(gv[0]+cfg.rolling/R*gv[2])/(2.*lever)
    left=fn*unit;right=left*np.array([1.,-1.,1.])
    weight=mass*gv
    ground=-weight-left-right
    L=np.cross(cm,weight)+np.cross(point,left)+np.cross(d.site('right_palm').xpos,right)
    cop_x=(L[1]+d.site('left_sole').xpos[2]*ground[0])/ground[2]
    tau=d.qfrc_bias.copy()
    jac=np.zeros((3,m.nv))
    for side,f in zip(C.SIDES,(left,right)):
        mj.mj_jacSite(m,d,jac,None,m.site(side+'_palm').id)
        tau-=jac.T@f
        foot=d.site(side+'_sole').xpos.copy()
        foot[0]=cop_x
        mj.mj_jac(m,d,jac,None,foot,m.body(side+'_ankle_roll_link').id)
        tau-=jac.T@(ground*.5)
    arm=abs(tau[6:35][C.IDX])
    yp=abs(tau[6:35][[20,21,27,28]])
    sole=m.geom('left_foot').id
    half=m.geom_size[sole,0]
    cx=d.geom_xpos[sole,0]
    posture_error=np.minimum(q[7:36]-m.jnt_range[1:30,0],m.jnt_range[1:30,1]-q[7:36]).min()
    plant_limits=m.jnt_actfrcrange[1:30,1]
    viol=np.maximum(abs(tau[6:35])-plant_limits,0.)
    return dict(policy=tag,mu_slide=mu,ik_error=float(err),joint_margin_rad=float(posture_error),
        cm_x_mm=1000.*float(cm[0]),cm_z_mm=1000.*float(cm[2]),mass_kg=float(mass),
        foreaft_m=float(x),ball_gap_m=float(dist),pitch_rad=p.ang,waist_rad=p.waist,
        palm_mm=float(p.hz*1000.),palm_force_N=float(fn),forward_total_N=float(-left[0]*2.),
        lift_total_N=float(left[2]*2.),support_N=float(ground[2]),mu_required=float(abs(ground[0]/ground[2])),
        cop_x_mm=float(cop_x*1000.),sole_x_mm=float(cx*1000.),sole_half_mm=float(half*1000.),
        cop_margin_mm=float((half-abs(cop_x-cx))*1000.),shoulder_peak_Nm=float(arm.max()),
        wrist_py_Nm=float(yp.max()),rated_over_Nm=float(viol.max()),
        residual=float(abs(tau[:6]).max()))

def main():
    w=F.World();rows=[]
    for tag in ('standard','slow','close','two','high','glide_dr','lean_pair','lean'):
        spec=F.PLANS.get(tag,EXTRA.get(tag))
        for mu in (0.,.14,.28):
            z=inspect(w,tag,spec,mu)
            print('%-10s mu %.2f err %.2g CoP %+6.1fmm margin %+6.1fmm shoulder %.2f Nm residual %.1g'%(
                tag,mu,z['ik_error'],z['cop_x_mm'],z['cop_margin_mm'],z['shoulder_peak_Nm'],z['residual']),flush=True)
            rows.append(z)
    F.dump(F.ROOT/'balance.json',rows)
    write_csv(F.ROOT/'balance.csv',rows)
if __name__=='__main__':main()
