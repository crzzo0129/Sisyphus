"""Optional independent fixed-world reruns with a single changed condition.

The nominal threshold, gains, geometry and gait are held constant across
physical mass tests. Here the controller *does* know the new scene mass.
The trigger reads simulated contact forces, not a hidden label or timer.
"""
from replay_grade import *

def run_variant(name,base='ramp_chest_15b',*,mass=None,grade=None,push=None,slope=None,
        duration=None,confirm=None):
    p,c,plan,g,(sc,o,_)=parameters(base)
    if mass is not None:sc=replace(sc,mass=mass)
    if grade is not None:g=replace(g,final_deg=grade)
    if push is not None:c=replace(c,push=push)
    if slope is not None:c=replace(c,slope=slope)
    if duration is not None:p=replace(p,duration=duration)
    if confirm is not None:c=replace(c,confirm=confirm)
    return drive(name,p,c,short=False,save=True,log=0,plan=plan,grade=g,config=(sc,o,p))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--base',default='ramp_chest_15b')
    for k in ('mass','grade','push','slope','duration','confirm'):ap.add_argument('--'+k,type=float)
    args=ap.parse_args()
    _,out=run_variant(**vars(args))
    print(out)
