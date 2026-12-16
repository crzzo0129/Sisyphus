"""Frozen-controller perturbations for the support transfer alone.

Each entry starts from rest and changes just one physical quantity.
The gains, target commands and time schedule are kept at nominal values.
"""
import argparse
from run_perturbations import Sweep, OUT, load_case, dump
from run_loaded import build_loaded
from run_steep_turn import steep_controller as payload
from run_approach import steep_controller as approach

OFFSETS={
    'y_mm':[0.,-.25,.25,-.5,.5,-1.,1.,-2.,2.,-4.,4.],
    'mass_kg':[0.,-.05,.05,-.10,.10,-.25,.25,-.5,.5,-1.,1.],
    'slope_deg':[0.,-.025,.025,-.05,.05,-.10,.10,-.25,.25,-.5,.5]}
CASES=('loadedturn','payload30soft','approach14')
def scan(key='payload30soft',policy=None):
    if policy is None:
        spec=load_case(key)
        builder=build_loaded if key=='loadedturn' else payload if key=='payload30soft' else approach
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
            r=sim.test(*opt,end=control.N,show=False)
            if not 174.<=r['final_heading_deg']<=186. or min(r['feet_abs_deg'])<55.:
                r['failures'].append('turn')
            if abs(r['dx_m'])>.065 or abs(r['dy_net_mm'])>65.:
                r['failures'].append('displacement')
            if r['end_speed_mm_s']>5.:
                r['failures'].append('stop')
            r['success']=not r['failures']
            r['offset']=delta
            results.append(r)
            print(key,group,delta,'pass' if r['success'] else ','.join(r['failures']),flush=True)
            dump(OUT/(key+'_transfer_scan.json'),rows)
        print(group,sum(int(row['success']) for row in results),'/',len(results),flush=True)
    return rows
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases',nargs='*',default=list(CASES))
    args=parser.parse_args()
    if any(k not in CASES for k in args.cases):parser.error('Unknown case')
    for key in args.cases:scan(key)
