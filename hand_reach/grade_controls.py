"""Frozen-terrain controls for the handover experiment.

These ablations retain every collision and the exact causal detection logic.
The alternative posture simply maintains the original hand-to-stone reach.
"""
from replay_grade import *

def only_hands(base='ramp_chest_15b',name='grade_hands_15',short=False,save=True):
    p,c,plan,g,config=parameters(base)
    runner,xml,o,_=setup(plan,g,p,config)
    ref=runner.ref.b
    dist=chest_D(IK(runner.replica),ref.ang,ref.waist,ref.pz)
    # Match the speed ramp and nominal feet. Preserve the original arm
    # trajectories and level trunk instead of closing the chest separation.
    p=replace(p,ang=ref.ang,waist=ref.waist,px=ref.px,pz=ref.pz,
        hy=ref.hy,hz=ref.hz,gap=ref.bx-dist,gweight=0.,cguard=0.,
        trigger=-.2,share=0.)
    c=replace(c,wg0=0.,bx_recenter=0.)
    return drive(name,p,c,short=short,save=save,log=0,plan=plan,grade=g,config=config)

if __name__=='__main__':
    only_hands(*sys.argv[1:])
