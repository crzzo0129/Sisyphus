"""Rebuild the disturbance map and compare three 50 Hz control laws."""
import argparse
from phase_sweep import *
from run_observed import setup_observed,stress_conditions,mixed_conditions
from load_jacobian import approximate,design
from certify import digest

def prepare(build=False):
    system=setup_observed()
    b,sv,observer,response=system
    maps=OUT/'phase_map.npz'
    if build or not maps.exists():
        tag='disturbance_linearization'
        approximate(b,nominal='run_rolling30guard',label=tag)
        ff=design(b,label=tag,tag=None)
        make_map(b,response,ff).save(maps)
    phase=PhaseMap.load(maps)
    if not np.array_equal(phase.force,response.force) or not np.array_equal(phase.balance,response.balance):
        raise RuntimeError('Different nominal contact response. Regenerate the phase map.')
    if not np.array_equal(phase.lateral,b.K[:,:,36]):
        raise RuntimeError('Different nominal tracking gains. Regenerate the phase map.')
    hashes=dict(force=digest(phase.force),balance=digest(phase.balance),
                dynamic=digest(phase.dynamic),lateral=digest(phase.lateral))
    reference=BASE/'cases'/'phase_map.json'
    if reference.exists() and hashes!=json.loads(reference.read_text(encoding='utf8')):
        raise RuntimeError('Unexpected coefficient hashes')
    dump(OUT/'phase_map.json',hashes)
    return system,phase

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variants',nargs='*',default=['fixed','static','phase'])
    parser.add_argument('--group',choices=['stress','test','dev','grid','mixed'],default='test')
    parser.add_argument('--build',action='store_true',help='recompute local dynamics and disturbance responses')
    opt=parser.parse_args()
    if any(x not in ('fixed','static','phase','scalar','build') for x in opt.variants):parser.error('Use fixed, static, phase, scalar or build')
    system,maps=prepare(opt.build or 'build' in opt.variants)
    cases={'stress':stress_conditions,'test':held_out,'dev':difficult,'grid':grid,'mixed':mixed_conditions}[opt.group]()
    for item in opt.variants:
        if item=='scalar':
            from scalar_load import run_scalar
            run_scalar(system,maps,'phase_'+opt.group+'_scalar',cases)
        elif item!='build':run_variant(system,item,'phase_'+opt.group+'_'+item,cases,maps)
if __name__=='__main__':main()
