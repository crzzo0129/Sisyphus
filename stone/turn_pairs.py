"""Holdout comparison of residual policies with gain feedback left on.

Both members of each pair start from the same rest pose on the same model.
The first pass records every loaded shoulder sample against the original
triangles. The ten clearance probes at 20 ms match the observer screening
suite. The full validation of a nominated rollout is a separate operation.
"""
from pathlib import Path
import os,json,csv,hashlib,argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from .screen import Meter
from .pivot_trials import run
from brace.pivot.scene import mesh_query
import numpy as np
import mujoco as mj

class Audit(Meter):
    def __init__(self,m,dec):
        super().__init__(m,dec)
        self.m=m
        self.labels=('right_shoulder_roll_link','right_shoulder_yaw_link')
        self.gids={m.geom(k).id:k for k in self.labels}
        self.ball=m.geom('stone').id
        self.probes=[('right_hip_roll_link','right_palm'),('right_hip_pitch_link','right_palm'),
            ('right_hip_roll_link','right_pad_8'),('left_hip_roll_link','left_palm'),('torso_link','left_wrist_roll_link'),
            ('chest_pad','left_shoulder_yaw_link'),('torso_link','left_shoulder_yaw_link'),('left_palm','right_palm'),
            ('left_hip_yaw_link','right_hip_yaw_link'),('left_foot','right_foot')]
        self.test=[(m.geom(x).id,m.geom(y).id) for x,y in self.probes]
        self.minimum=.02
        self.external=False
        self.valid=0
        self.misses=0
        self.maxgap=None
        self.heading=m.body('torso_link').id
        self.yaw=0.

    def observe(self,d,k,store):
        super().observe(d,k,store)
        if store[20]>0:
            c=d.contact
            for (a,b),j in zip(c.geom,c.efc_address):
                if j<0 or d.efc_force[j]<=0. or self.ball not in (a,b):continue
                other=b if a==self.ball else a
                if other not in self.gids:continue
                gap=mesh_query(self.m,d,self.gids[other],center=d.geom_xpos[self.ball])[0]
                self.valid+=1
                self.misses+=int(gap>0.)
                if self.maxgap is None or gap>self.maxgap:self.maxgap=gap
        if k==self.dec-1:
            self.minimum=min(self.minimum,*[mj.mj_geomDistance(self.m,d,a,b,.020,None) for a,b in self.test])
            self.yaw=abs(np.degrees(np.arctan2(d.xmat[self.heading,3],d.xmat[self.heading,0])))
        if np.any(d.qfrc_applied) or np.any(d.xfrc_applied):self.external=True

    def report(self,r,q,v,F):
        a=min(len(F),5380)
        progress=q[a,36]-q[0,36]
        palms=F[:a,:18].reshape(-1,2,9).sum(2)
        dual=np.mean((palms>5.).all(1))
        end=np.linalg.norm(v[-1,35:38])
        # Keep the exact same physical criteria for both members.
        basic=bool(r['horizon'] and r['floor_under10_ms']==0 and r['floor_ball_gap_um']<=1.e-6 and
             r['support_min']>=5. and r['sole_min']>=20. and r['other']<=1.e-5 and not self.external and
             r['joint_gap']>=0. and r['tau_peak']<=1.00001 and progress>=.4 and dual>=.99 and self.yaw>=174. and
             max(abs(r['left_deg']-180),abs(r['right_deg']-180))<=10. and r['progress_m']>=3.5 and
             r['rollback_m']<.02 and end<=.005 and self.minimum>=0. and r['sequence'])
        mesh=bool(self.valid>0 and self.misses==0)
        return dict(start_sha=hashlib.sha256(q[0].tobytes()).hexdigest(),entry_10s76_m=progress,
                    dual_fraction=dual,clearance_mm=self.minimum*1000.,heading_deg=self.yaw,
                    external=self.external,end_mps=end,shoulder_samples=self.valid,
                    misses=self.misses,worst_um=self.maxgap*1.e6 if self.valid else None,
                    mechanical=basic,mesh_ok=mesh,screen_pass=bool(basic and mesh),
                    strict_sequence=bool(basic and mesh and r['clean']))

def offsets(key):
    root=Path(__file__).resolve().parents[1]/'brace'/'pivot'/'cases'
    if key=='small':return list(product([-.1,0.,.1],[-.05,0.,.05],[-1.,0.,1.]))
    if key=='unseen':
        gen=np.random.default_rng(47839)
        return (gen.uniform(-1,1,(48,3))*np.array([.38,.088,2.1])).tolist()
    suffix='' if key=='grid' else '-'+key
    return [k['offsets'] for k in json.loads((root/('observed_fixed'+suffix+'.json')).read_text())]

def one(job):
    name,s,m,y,reserve,phase,off,group,idx=job
    return dict(group=group,case=idx,**run((name,s,m,y,reserve,phase,off),inspector=Audit))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('model')
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--set',choices=['small','grid','mixed','stress','unseen'],nargs='+',default=['unseen'])
    p.add_argument('--limit',type=int)
    a=p.parse_args()
    jobs=[(a.model,12.+s,30.+m,y,None,0.,b,key,i) for key in a.set
           for i,(m,s,y) in enumerate(offsets(key)[:a.limit]) for b in [True,False]]
    a.out.parent.mkdir(parents=True,exist_ok=True)
    meta=dict(cases=jobs,sha256=hashlib.sha256(Path(a.model).read_bytes()).hexdigest(),version=mj.__version__)
    a.out.with_suffix('.json').write_text(json.dumps(meta,indent=2))
    with a.out.with_suffix('.csv').open('w',newline='') as f,ProcessPoolExecutor(max_workers=a.threads) as pool:
        for i,z in enumerate(pool.map(one,jobs)):
            if not i:
                w=csv.DictWriter(f,fieldnames=list(z))
                w.writeheader()
            if i%2:assert previous==z['start_sha']
            else:previous=z['start_sha']
            w.writerow(z)
            f.flush()
            print(i+1,len(jobs),z['group'],z['off'],z['episode_s'],z['passed'],z['misses'],z['screen_pass'],flush=True)
if __name__=='__main__':main()
