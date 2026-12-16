"""Single uninterrupted turn and three-metre uphill drive, from rest."""
from run_exit import *

def run_ascent(geometry=True):
    extension=load_case('ascent')
    initial=load_case(extension['base'])
    case=dict(initial,walk=initial['walk']+extension['walk'],
              reference_sha256=extension['reference_sha256'],
              target_distance_mm=extension['target_distance_mm'])
    rec,result=experiment(case,'ascent',geometry=geometry)
    counts={key:len(v['lift_intervals']) for key,v in result['support']['feet'].items()}
    print('Foot lifts from measured force and height',counts)
    if sum(counts.values())<extension['min_lifts']:
        raise RuntimeError('Not all steps completed')
    return rec,result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fast',action='store_true',help='omit mesh and separation probes')
    args=p.parse_args()
    run_ascent(geometry=not args.fast)
