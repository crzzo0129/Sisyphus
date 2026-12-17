"""Paired comparison of two 50 Hz controllers on a common grid."""
from adapt_motion import *
from run_long import build_long,load_case
from certify import digest
from run_rolling import model_for
import argparse

def mixed_conditions():
    # New mixed disturbances, generated after selecting the four compensation gains.
    return np.random.default_rng(20261217).uniform(-1.,1.,size=(16,3))*[.48,.095,3.5]

def stress_conditions():
    # A wider test. Keep both controllers on the same array and in the same order.
    return np.random.default_rng(192701).uniform(-1.,1.,size=(32,3))*[.85,.185,3.5]

def setup_observed(identify=False):
    spec=load_case('rolling30guard')
    base,sv=build_long(load_case('long30'))
    s=model_for(base,spec)
    reference='run_rolling30guard'
    if not (OUT/(reference+'.npz')).exists():s.trial(sv,reference)
    with np.load(OUT/(reference+'.npz')) as a:
        if not all(digest(a[k])==v for k,v in spec['reference_sha256'].items()):
            raise ValueError('Unexpected reference motion. Rebuild rolling30guard before calibration.')
    if identify:observer_test(s,'obs40')
    observer=JointObserver.calibrate(s,ridge=.1)
    response=Response.build(s,reference)
    np.savez_compressed(OUT/'observer_coefficients.npz',**observer.export())
    np.savez_compressed(OUT/'response40.npz',force=response.force,balance=response.balance)
    return s,sv,observer,response

def paired(parts):
    args=setup_observed(identify='identify' in parts)
    for key in parts:
        if key=='identify':continue
        enabled=key in ('adaptive','adaptive-mixed','adaptive-stress','noise')
        conditions=(stress_conditions() if key.endswith('stress') else
                    mixed_conditions() if key.endswith('mixed') or key=='noise' else grid())
        batch(*args,tag='observed_'+key,enabled=enabled,full=True,conditions=conditions,
              noise=.10 if key=='noise' else 0.)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('parts',nargs='*',default=['fixed','adaptive'],
                   help='identify fixed adaptive fixed-mixed adaptive-mixed noise fixed-stress adaptive-stress')
    args=p.parse_args()
    if any(k not in ('identify','fixed','adaptive','fixed-mixed','adaptive-mixed','noise','fixed-stress','adaptive-stress') for k in args.parts):p.error('Unknown comparison')
    paired(args.parts)
