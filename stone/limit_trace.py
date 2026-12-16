"""Independently re-run selected branch trials and localize sub-step peaks."""
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv
from .screen import evaluate
import numpy as np

def trace(par):
    policy,row=par
    events=[]
    def save(m,s,p,q,v,f,tau):
        ratio=abs(tau)/m.jnt_actfrcrange[1:30,1]
        pairs=np.argwhere(ratio>=.9999)
        idx=np.unravel_index(ratio.argmax(),ratio.shape)
        if not len(pairs):pairs=[idx]
        hits=np.count_nonzero(ratio.max(1)>=.9999)
        for frame,j in pairs:
            ev=dict(case=row['case'],branch=row['branch'],mass=row['mass'],slope=row['slope'],
                shoulder=row['shoulder_rms_fraction'],frame=frame,time_s=round(s.dt*frame,6),
                joint=m.joint(1+int(j)).name,ratio=ratio[frame,j],tau=tau[frame,j],ms=hits*2.,
                hit=bool(ratio[frame,j]>=.9999),
                palmL=f[frame,:9].sum(),palmR=f[frame,9:18].sum(),chest=f[frame,19],
                footL=f[frame,22],footR=f[frame,23],tangential_speed=v[frame,35])
            events.append(ev)
    out=evaluate((policy,float(row['slope']),float(row['mass']),int(row['branch']),
                int(row['seed']),2,1,1.,5.8,.1,.03,.03,False,None),inspect=save)
    for rec in events:
        rec.update(sat_ms_delta=out['sat_ms']-float(row['sat_ms']),
                 path_delta=out['x']-float(row['x']),effort_delta=out['effort_peak']-float(row['effort_peak']),
                 same_pass=out['after_catch']==(row['after_catch']=='True'))
    return events

def main():
    p=argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('cases',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--branch',type=int,choices=[0,1],default=0)
    p.add_argument('--all',action='store_true')
    o=p.parse_args()
    with o.cases.open(newline='') as f:
        jobs=[(o.model,row) for row in csv.DictReader(f) if int(row['branch'])==o.branch and
               (o.all or (float(row['sat_ms'])>0. and row['after_catch']=='True'))]
    jobs.sort(key=lambda r:-float(r[1]['sat_ms']))
    wrote=0
    with ProcessPoolExecutor(max_workers=o.threads) as pool,o.out.open('w',newline='') as f:
        for n,events in enumerate(pool.map(trace,jobs)):
            if not wrote:
                writer=csv.DictWriter(f,fieldnames=list(events[0]))
                writer.writeheader()
            writer.writerows(events)
            wrote+=len(events)
            f.flush()
            print(n+1,'of',len(jobs),events[0]['joint'],events[0]['time_s'],events[0]['ms'],flush=True)
    print(wrote,'event rows')
if __name__=='__main__':main()
