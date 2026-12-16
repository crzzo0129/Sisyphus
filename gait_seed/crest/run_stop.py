"""Reproduce the position-only stop experiment, one 500-Hz simulation at a time."""
from adaptive_stop import Target,fresh_adaptive,experiments,OUT
from deck_feedback import proposals
from run_crest import validate
from roll_check import inspect_rolling
from braking_cone import analyze as cone
from reach_certificate import evaluate as reach
from stop_sensitivity import analyze as noise
import argparse,json

def recipe(fixed=0):
    return Target(touchdown=2,detach_mode=1,fixed=fixed),proposals()[11]

def verification(name,extra=True):
    result=validate(name)
    if not result['passed']:raise RuntimeError('Physical audit failed.')
    r=inspect_rolling(name)
    if not r['passed']:raise RuntimeError('Coast comparison failed.')
    if extra:
        cone(name)
        reach(name)
        meta=json.loads((OUT/(name+'.json')).read_text(encoding='utf8'))
        if meta.get('adaptive') and not meta['adaptive']['target']['fixed']:noise(name)

def run(name,index,fixed=0,trace_only=False,reference='17b'):
    target,cap=recipe(fixed)
    info=fresh_adaptive(name,reference,experiments()[index],target,cap)
    if not trace_only:
        if not info['with_contact_screen']:
            raise RuntimeError('Full-run screening failed. Raw files kept for inspection.')
        verification(name)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('names',nargs='+')
    p.add_argument('--index',type=int,default=0)
    p.add_argument('--fixed',type=int,default=0,help='Optional fixed full gait count instead of the adaptive count.')
    p.add_argument('--reference',choices=('17b','18e'),default='17b')
    g=p.add_mutually_exclusive_group()
    g.add_argument('--trace-only',action='store_true');g.add_argument('--validate-only',action='store_true')
    p.add_argument('--no-extra',action='store_true',help='When validating, skip cone, reach and sensitivity reports.')
    a=p.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.validate_only:
        for tag in a.names:verification(tag,not a.no_extra)
    elif len(a.names)==1:run(a.names[0],a.index,a.fixed,a.trace_only,a.reference)
    else:p.error('Specify one new name per simulation. For validation alone, several names are allowed.')
