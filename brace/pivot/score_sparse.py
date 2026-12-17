"""Count matched phase screens and verify encoder-only runtime parity."""
from pathlib import Path
import argparse,json,math
from score_phase import screen_issues

def read(root,key):
    return json.loads((root/(key+'.json')).read_text(encoding='utf8'))

def validate(a,b,n):
    if len(a)!=n or len(b)!=n:raise ValueError('Wrong sample count')
    if len(set(tuple(z['offsets']) for z in a))!=n:raise ValueError('Repeated case')
    for x,y in zip(a,b,strict=True):
        if x['offsets']!=y['offsets']:raise ValueError('Unpaired offsets')
        for r in (x,y):
            issues=screen_issues(r)
            if set(issues)!=set(r['failures']) or bool(issues)==r['success']:raise ValueError('Acceptance mismatch')
            if not r['full'] or r['interval_s']!=.002:raise ValueError('Incomplete trial')
            if r['sphere_ground']['samples']!=round(r['duration_s']/.002):raise ValueError('Missing samples')
    return dict(first_passed=sum(x['success'] for x in a),second_passed=sum(y['success'] for y in b),
            second_completed=sum(y['duration_s']==69.5 for y in b),
            second_also_over_6mm=sum(y['success'] and y['clearance_mm_20ms']>=6. for y in b),
            gains=sum(not x['success'] and y['success'] for x,y in zip(a,b)),
            losses=sum(x['success'] and not y['success'] for x,y in zip(a,b)))

def report(root):
    z={}
    for item in read(root,'sparse_parity'):
        if max(item[k] for k in ('estimate_discrepancy','maximum_target_error','fixed_bias_change'))>1e-10:
            raise ValueError('Runtime contrast discrepancy')
        n=item['count']
        if item['calibration']['joints']!=[18,19][:n]:raise ValueError('Unexpected joint channels')
        if abs(sum(item['calibration']['kernel']))>1e-10:raise ValueError('Expected zero-sum filter')
        z['scalar_to_'+str(n)+'_channel']=validate(read(root,'phase_test_scalar'),read(root,'phase_test_sparse'+str(n)),24)
    first,second=[read(root,'phase_matched_'+key) for key in ('scalar','phase')]
    z['matched_scalar_to_separate']=validate(first,second,12)
    for i,(a,b) in enumerate(zip(first,second)):
        dm,ds,dy=a['offsets']
        if not math.isclose(dm+4.7*ds,(-.9,0.,.9)[i//4],abs_tol=1e-10) or dy:raise ValueError('Index mismatch')
        f=lambda p:p['estimated'][0]+4.7*p['estimated'][1]
        if abs(f(a)-f(b))>1e-10:raise ValueError('Different predicted load')
    return z

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',default='cases')
    root=Path(__file__).resolve().parent/parser.parse_args().folder
    print(json.dumps(report(root),indent=2))
