"""Extra arm challenges to the switch baseline, with an explicit warning.

From the same load-triggered state, a controller is allowed to voluntarily
clip the shoulder position-servo demand BEFORE the actual intervention. Once
the physical limit changes no software clamp is applied. This separates the
warning response from plant saturation; the MuJoCo cap unchanged before the
event is audited by fair_push.py. Other policies adjust a lean target or a
friction-aware sliding strategy, never the physical contact coefficients.
"""
from dataclasses import dataclass,replace
import argparse
import numpy as np
import fair_push as F

@dataclass(frozen=True)
class Advanced(F.Policy):
    # Time before hardware derating to begin a voluntary command clamp.
    prep_s: float=0.
    smooth_s: float=0.
    prep_extra: float=0.
    waist_add: float=0.
    px_mm: int=0
    gap_hold: float=0.
    include_drag: bool=False
    tangent_weight: float=.06
    tangent_limit: float=.182
    def reshape(self,mode,p,c):
        if mode=='hands':
            p=replace(p,waist=p.waist+self.waist_add,px=p.px+self.px_mm*.001,
                gweight=self.gap_hold,cguard=17. if self.gap_hold else 0.)
        return p,c
    def prepare(self,local,mode,cap,lead_ms):
        old=local.action
        lead=lead_ms*.001
        kp=local.ctl.Kp[F.C.IDX]
        first=max(0.,lead-self.prep_s)
        nmax=round((F.DURATION-F.GATE)/F.DT)
        requested=np.zeros((nmax,6));bound=np.full(nmax,25.)
        clipped=np.zeros(nmax,dtype=bool)
        if self.include_drag:
            original_cfg=local.ctl.cfg
            original_k=local.ctl.k
        def act(d,t):
            elapsed=t-F.GATE;ix=round(elapsed/F.DT)
            if self.include_drag:
                # BridgeController plans inside 65% of mu. Move this planning
                # box toward the known .28 limit as the paired stance forms.
                # local.ctl.cfg belongs to the inverse model only.
                w=F.blend(elapsed/self.fade)
                previous=original_cfg.mu_palm*.65
                target=previous+w*(self.tangent_limit-previous)
                assert 0.<target<=original_cfg.mu_palm+1.e-10
                local.ctl.cfg=replace(original_cfg,mu_palm=target/.65)
                local.ctl.k=replace(local.ctl.k,f_tangent=original_k.f_tangent+
                    w*(self.tangent_weight-original_k.f_tangent))
            ctrl=old(d,t)
            q=d.qpos[7+F.C.IDX]
            tau=(ctrl[F.C.IDX]-q)*kp
            requested[ix]=tau
            if self.prep_s and elapsed>=first-1.e-10 and ix<lead_ms//2:
                ramp=min(lead-first,self.smooth_s)
                w=F.blend((elapsed-first)/ramp) if ramp>0 else 1.
                value=min(25.,self.voluntary+w*(cap+self.prep_extra-self.voluntary))
                bound[ix]=value
                sat=abs(tau)>value
                if np.any(sat):
                    clipped[ix]=bool((abs(tau)-value).max()>1.e-7)
                    ctrl=ctrl.copy()
                    ctrl[F.C.IDX[sat]]=q[sat]+np.sign(tau[sat])*value/kp[sat]
            return ctrl
        local.action=act
        def finish(n):
            end=min(n,lead_ms//2)
            event=int(clipped[:end].sum())
            assert not clipped[end:n].any()
            return dict(pre_clip_steps=event,pre_steps=end,software_after_steps=0,
                pre_clip_pct=100.*event/max(1,end),pre_command_min_Nm=float(bound[:end].min()) if end else None,
                pre_QP_peak_Nm=float(abs(requested[:end]).max()) if end else None),dict(
                    requested=requested[:n],voluntary_cap=bound[:n],pre_clipped=clipped[:n])
        return finish

# First four policies use a separate command bound prior to physical
# derating. They continue to allow plant saturation after the event.
EXTRA={
    'warn':Advanced(box='saturate',prep_s=10.),
    'warn_soft':Advanced(box='saturate',prep_s=10.,smooth_s=.76),
    'warn_last':Advanced(box='saturate',prep_s=.76,smooth_s=.76),
    'warn_long':Advanced(box='saturate',prep_s=10.,smooth_s=4.324),
    'warn_slow':Advanced(box='saturate',prep_s=10.,speed=.125),
    'warn_up':Advanced(box='saturate',prep_s=10.,lift_mm=15),
    'warn_lower':Advanced(box='saturate',prep_s=10.,lift_mm=-15),
    'warn_safe':Advanced(box='ramp',prep_s=10.,taper=.38),
    'glide_dr':Advanced(pair=1.,lift_mm=45,shear=-.38,include_drag=True,tangent_limit=.28,
        tangent_weight=.16,fade=3.08),
    'lean_pair':Advanced(pair=1.,lift_mm=35,width_mm=9,shear=-.38,include_drag=True,tangent_limit=.28,
        tangent_weight=.16,fade=3.08,waist_add=.10,pitch=.08,px_mm=30,pelvis_mm=-4,
        reach_mm=-100,gap_hold=3.),
    'lean':Advanced(lift_mm=20,width_mm=9,waist_add=.10,pitch=.08,px_mm=30,pelvis_mm=-4,
        reach_mm=-100,gap_hold=3.,speed=.13),
}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--policies',nargs='+',choices=tuple(EXTRA),default=['warn'])
    ap.add_argument('--leads',nargs='+',type=int,default=[4324])
    ap.add_argument('--caps',nargs='+',type=int,default=[7])
    ap.add_argument('--modes',nargs='+',choices=F.MODES,default=F.MODES)
    ap.add_argument('--skip-existing',action='store_true')
    args=ap.parse_args()
    w=F.World()
    for ms in args.leads:
        for cap in args.caps:
            for tag in args.policies:
                w.run(tag,EXTRA[tag],ms,cap,args.modes,args.skip_existing)
if __name__=='__main__':main()
