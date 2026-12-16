"""Single-factor perturbations with the frozen 12-degree controller."""
from run_loaded import build_loaded,load_case,OUT,dump
from run_perturbations import Sweep
import argparse

GRID={
    'y':[-7.3,-7.45,-7.15,-7.6,-7.,-7.8,-6.8,-8.3,-6.3,-9.3,-5.3,0.],
    'mass':[25.,24.95,25.05,24.9,25.1,24.75,25.25,24.5,25.5,24.,26.,27.,30.],
    'slope':[12.,11.97,12.03,11.94,12.06,11.9,12.1,11.75,12.25,11.5,12.5,11.,13.,14.]}

def scan(groups=('y','mass','slope'),case='loadedwalk'):
    policy=build_loaded(load_case('loadedturn'),[load_case(case)])[:2]
    sim=Sweep(control=policy)
    result={}
    for group in groups:
        result[group]=rows=[]
        for value in GRID[group]:
            inputs={'dy':-7.3,'mass':25.,'slope':12.}
            parameter='dy' if group=='y' else group
            inputs[parameter]=value
            rows.append(sim.test(**inputs))
            dump(OUT/(case+'_scan.json'),result)
        print(group,sum(int(row['success']) for row in rows),'/',len(rows),flush=True)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('groups',nargs='*',default=list(GRID))
    args=parser.parse_args()
    if any(group not in GRID for group in args.groups):
        parser.error('supported groups are y, mass and slope')
    scan(args.groups)
