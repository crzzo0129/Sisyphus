"""Paired mixed-load screens. Keep this comparison separate from PHASE.md."""
import argparse
from phase_sweep import *
from extended_response import ExtendedTargets

def challenge():
    # One independent permutation per coordinate. All offsets increase load.
    rng=np.random.default_rng(268185)
    n=24
    ranks=np.stack([rng.permutation(n) for _ in range(3)],axis=1)
    u=(ranks+rng.uniform(size=ranks.shape))/n
    return np.array([.35,.11,-3.5])+u*np.array([.65,.08,7.])

def review():
    from run_observed import stress_conditions
    a=stress_conditions();b=held_out()
    # Six previously seen failures. These are for development and diagnostics.
    return [a[14],a[18],b[21],(0.,.5,0.),(.8,.135,1.),(1.,.15,-1.)]

def compare(system,maps,points,mode='extended',name='challenge',noise=0.):
    s,sv,observer,phase=setup_variant(system,'phase',maps)
    if mode=='phase':targets=phase;settings=('phase',)
    elif mode=='extended':targets=ExtendedTargets(s.u,s.K,maps);settings=('extension',)
    else:raise ValueError(mode)
    return batch(s,sv,observer,targets,tag=name+'_'+mode,conditions=points,
                 params=settings,full=True,noise=noise)

def main():
    from run_phase import prepare
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('modes',nargs='*',default=['phase','extended'])
    parser.add_argument('--group',choices=['challenge','review'],default='challenge')
    parser.add_argument('--noise',type=float,default=0.,help='independent noise in mrad for startup sensing only')
    args=parser.parse_args()
    system,maps=prepare()
    cases={'challenge':challenge,'review':review}[args.group]()
    label=args.group+('_noisy' if args.noise else '')
    for mode in args.modes:compare(system,maps,cases,mode,label,args.noise)

if __name__=='__main__':main()
