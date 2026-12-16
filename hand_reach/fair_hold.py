"""Hold-only changes for an early voluntary shoulder command limit.

The ball, gravity, contact model and physical cap sequence stay unchanged.
At the end of walking, alternative holding controllers can center commanded
hand forces, make the terminal palm poses symmetric, or add actuator damping.
The actual clipped command is always logged. Publication replay starts from
the common load-triggered state as in the main sweep.
"""
from dataclasses import dataclass,replace
import argparse,json
import numpy as np
import fair_push as F
from fair_custom import Advanced
C=F.C

@dataclass(frozen=True)
class Stop(Advanced):
    box:str='saturate'
    prep_s:float=10.
    begin:float=42.78
    length:float=.68
    mix_force:float=0.
    mix_pose:float=0.
    raise_mm:float=0.
    kd_arm:float=0.
    kd_waist:float=0.
    kd_leg:float=0.
    wz:float=0.
    wy:float=0.
    feedback:float=0.
    hand_weight:float=0.
    stop_bias:float=0.
    def prepare(self,local,mode,cap,lead_ms):
        ref=local.ref;orig=ref.at
        defaults=local.ctl.k
        def shape(t):
            alpha=F.blend((t-self.begin)/self.length)
            if not alpha:return orig(t)
            g=ref.g;p=ref.plan
            if self.mix_pose or self.raise_mm:
                ref.g=replace(g,recover=g.recover*(1.-alpha*self.mix_pose),
                    hand_clear=g.hand_clear*(1.-alpha*self.mix_pose))
                ref.plan=replace(p,hz=p.hz+.001*self.raise_mm*alpha)
            try:values=orig(t)
            finally:ref.g=g;ref.plan=p
            if self.mix_force:values[7][:]+=alpha*self.mix_force*(.5-values[7])
            return values
        ref.at=shape
        initial=local.action
        damping=np.repeat([self.kd_leg,self.kd_waist,self.kd_arm],[12,3,14])
        def damped(d,t):
            w=F.blend((t-self.begin)/self.length)
            if not w:return initial(d,t)
            if self.wz or self.wy or self.feedback or self.hand_weight or self.stop_bias:
                goal=dict(ball_wn=self.wz,lateral_ball_wn=self.wy,ball_y_weight=self.feedback,
                    f_hand=self.hand_weight,bias_steer=self.stop_bias)
                vals={k:getattr(defaults,k)+w*(target-getattr(defaults,k)) for k,target in goal.items() if target}
                local.ctl.k=replace(local.ctl.k,**vals)
            cmd=initial(d,t)
            if np.any(damping):
                cmd=np.clip(cmd-w*damping*d.qvel[6:35]/local.ctl.Kp,
                            local.ctl.umin,local.ctl.umax)
            return cmd
        local.action=damped
        return super().prepare(local,mode,cap,lead_ms)

@dataclass(frozen=True)
class FinalBox(Stop):
    hold_box_Nm:float=12.22
    def planning_limit(self,elapsed,lead,cap):
        previous=super().planning_limit(elapsed,lead,cap)
        weight=F.blend((elapsed+F.GATE-self.begin)/self.length)
        return previous+weight*(self.hold_box_Nm-previous)

OPTIONS={
    'center':Stop(mix_force=1.),
    'mirror':Stop(mix_force=1.,mix_pose=1.),
    'mirror_soft':Stop(mix_force=1.,mix_pose=1.,length=1.14),
    'pose':Stop(mix_pose=1.),
    'midway':Stop(mix_force=.6,mix_pose=.6),
    'strong':Stop(mix_force=1.,mix_pose=1.,hand_weight=.06),
    'badapt':Stop(wz=4.,wy=3.,feedback=2.),
    'fast':Stop(wz=8.,wy=7.,feedback=5.),
    'bias_stop':Stop(stop_bias=10.),
    'velocity':Stop(kd_arm=.3,kd_waist=.65,kd_leg=.3),
    'velocity2':Stop(kd_arm=.9,kd_waist=1.2,kd_leg=.9),
    'velocity3':Stop(kd_arm=1.5,kd_waist=2.,kd_leg=1.5),
    'calm':Stop(kd_arm=.9,kd_waist=1.2,kd_leg=.8,mix_force=1.,mix_pose=1.),
    'calm_low':Stop(kd_arm=.7,kd_waist=1.,kd_leg=.4,mix_force=1.,mix_pose=1.,raise_mm=-20.),
    'calm_high':Stop(kd_arm=.7,kd_waist=1.,kd_leg=.4,mix_force=1.,mix_pose=1.,raise_mm=20.),
}

EXTRA_STOP={
    'box7':FinalBox(hold_box_Nm=7.),
    'box8':FinalBox(hold_box_Nm=8.),
    'box9':FinalBox(hold_box_Nm=9.4),
    'box10':FinalBox(hold_box_Nm=10.),
    'box12':FinalBox(hold_box_Nm=12.22),
    'box15':FinalBox(hold_box_Nm=15.04),
    'box18':FinalBox(hold_box_Nm=17.86),
    'box21':FinalBox(hold_box_Nm=20.68),
    'box12d':FinalBox(hold_box_Nm=12.22,kd_arm=.8,kd_waist=1.2,kd_leg=.5),
    'box15d':FinalBox(hold_box_Nm=15.04,kd_arm=.8,kd_waist=1.2,kd_leg=.5),
}

DAMP_GRID={
    'mid_amp':Stop(kd_arm=.55,kd_waist=.9,kd_leg=.55),
    'high_amp':Stop(kd_arm=.70,kd_waist=1.,kd_leg=.80),
    'body_amp':Stop(kd_arm=.30,kd_waist=1.8,kd_leg=1.2),
    'arm_amp':Stop(kd_arm=1.2,kd_waist=.8,kd_leg=.50),
    'full_amp':Stop(kd_arm=1.75,kd_waist=2.3,kd_leg=1.75),
    'gentle':Stop(kd_arm=.9,kd_waist=1.2,kd_leg=.9,wz=4.5,wy=4.5,feedback=2.3),
    'gentle_low':Stop(kd_arm=.9,kd_waist=1.2,kd_leg=.9,wz=4.,wy=3.,feedback=2.),
    'gentle_hi':Stop(kd_arm=1.5,kd_waist=2.,kd_leg=1.5,wz=4.5,wy=4.5,feedback=2.3),
    'fb_slow':Stop(kd_arm=.9,kd_waist=1.2,kd_leg=.9,wz=4.),
    'bias_plus':Stop(kd_arm=.9,kd_waist=1.2,kd_leg=.9,stop_bias=10.),
    'mix_half':Stop(kd_arm=.9,kd_waist=1.2,kd_leg=.9,mix_force=.5),
    'bias_low':Stop(kd_arm=.55,kd_waist=.9,kd_leg=.55,wz=4.5,wy=4.5,feedback=2.3,stop_bias=5.),
}

def main():
    menu={**OPTIONS,**DAMP_GRID,**EXTRA_STOP}
    ap=argparse.ArgumentParser()
    ap.add_argument('--policies',nargs='+',choices=tuple(menu),default=['center','mirror'])
    ap.add_argument('--leads',nargs='+',type=int,default=[4324])
    ap.add_argument('--caps',nargs='+',type=int,default=[7])
    ap.add_argument('--modes',nargs='+',choices=F.MODES,default=F.MODES)
    ap.add_argument('--skip-existing',action='store_true')
    a=ap.parse_args()
    w=F.World()
    for ms in a.leads:
        for cap in a.caps:
            for tag in a.policies:
                w.run(tag,menu[tag],ms,cap,a.modes,a.skip_existing)
if __name__=='__main__':main()
