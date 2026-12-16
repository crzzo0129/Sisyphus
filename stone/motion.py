"""Sample nominal brace gait phases for policy inputs and resets.

A saved phase cycle contains neither an applied root force nor a model of the
environment. It supplies posture and target hints only.
"""
import argparse, json
from pathlib import Path
import numpy as np
import mujoco as mj
from .model import BASE,Scene,build

def read(name):
    return json.loads((BASE/'stone'/('cycle_'+name+'.json')).read_text())

def extract(path,name):
    a=np.load(path)
    plan=json.loads(str(a['plan']))
    mode='back' if plan.get('direction',1)<0 else 'chest'
    t=a['t']
    step=t[1]-t[0]
    stride=round(.02/step)
    period=2*plan['period']
    steps=round(period/.02)
    assert abs(.02*steps-period)<1.e-7
    n=steps*stride
    v,q,u=a['qvel'],a['qpos'],a['ctrl']
    center=np.clip(round((len(q)-n)*.56),0,len(q)-n-1)
    grf=a['grf']
    valid=np.arange(max(0,center-n),min(len(q)-n-1,center+n))
    # Reset on a frame with even load on the two feet and low joint speeds.
    score=-np.minimum(grf[valid,0,2],grf[valid,1,2])/150.+.04*np.linalg.norm(v[valid,6:35],axis=1)
    p=valid[score.argmin()]
    p=round(p/stride)*stride
    idx=p+np.arange(steps)*stride
    Q=q[idx].copy()
    V=v[idx].copy()
    U=u[idx].copy()
    Q[:,36]-=Q[:,0]
    Q[:,0]=0.
    Q[:,39:43]=[1,0,0,0]
    Q[:,1]-=q[idx,37].mean()
    Q[:,37]-=q[idx,37].mean()
    Q[:,38]=.72
    if mode=='back':
        Q[Q[:,6]<0,3:7]*=-1.
    fw=(grf[idx,:,2]/55.).clip(0,1)
    hw=np.full_like(fw,.5)
    print('SEED',name,p,'cycle',steps,'error',np.linalg.norm(q[p,7:36]-q[p+n,7:36]),'start feet',fw[0])
    meta=dict(mode=mode,slope=plan['angle'],mass=plan['mass'],head=plan.get('head',False),
             vest=plan.get('vest',False),pads=plan.get('pads',False),speed=plan['speed'],period=period)
    ref=dict(meta=meta,q=Q,u=U,v=V,foot=fw,hand=hw,palm=np.zeros((len(Q),2,3)))
    def convert(a):
        if isinstance(a,np.ndarray):return a.round(7).tolist()
        return a
    fp=BASE/'stone'/('cycle_'+name+'.json')
    fp.write_text(json.dumps(ref,default=convert,separators=(',',':'))+'\n',newline='\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('npz')
    args=ap.parse_args()
    extract(args.npz,args.name)
