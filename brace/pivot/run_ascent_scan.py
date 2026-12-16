"""Direct matched-setting comparison with the transfer-only test."""
import argparse
from run_turn_scan import OFFSETS, Sweep, payload, approach, OUT, load_case, dump

def scan(key='walk30',policy=None):
    if policy is None:
        spec=load_case(key)
        builder=payload if key=='walk30' else approach
        policy=builder(spec)[:2]
    control,servos=policy
    sim=Sweep(control=(control,servos))
    nominal=[float(control.x0[0][37])*1000.,control.task.mass,control.task.slope]
    rows={}
    for j,(group,grid) in enumerate(OFFSETS.items()):
        results=rows[group]=[]
        for delta in grid:
            opt=nominal.copy()
            opt[j]+=delta
            r=sim.test(*opt,show=False)
            r['offset']=delta
            results.append(r)
            print(key,group,delta,'pass' if r['success'] else ','.join(r['failures']),flush=True)
            dump(OUT/(key+'_ascent_scan.json'),rows)
        print(group,sum(int(row['success']) for row in results),'/',len(results),flush=True)
    return rows

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case',nargs='?',default='walk30')
    args=parser.parse_args()
    scan(args.case)
