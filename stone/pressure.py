"""Observe collision forces without modifying the simulated contact problem."""
import numpy as np
import mujoco as mj
import torch

def label_map(m):
    label=np.full(m.ngeom,-1,dtype=np.int32)
    for j in range(m.ngeom):
        name=m.geom(j).name
        if '_pad_' in name:
            label[j]=int(name[-1])+(9 if name.startswith('right') else 0)
        elif 'head' in name:label[j]=18
        elif 'chest' in name or 'sternum' in name or 'torso' in name or name=='shell_logo_link':label[j]=19
        elif 'shoulder' in name or 'deltoid' in name:label[j]=20
        elif name!='floor' and not name.startswith('grade_'):label[j]=21
    # The loaded pivot uses an unchanged, headless turning model. Channel
    # 18 is then the dorsal pad and 20 only the intended shoulder hulls.
    if mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,'back_guard')>=0:
        for j in range(m.ngeom):
            name=m.geom(j).name
            if label[j]<18:continue
            if name=='back_guard':label[j]=18
            elif name=='chest_pad':label[j]=19
            elif name in ('right_shoulder_roll_link','right_shoulder_yaw_link'):label[j]=20
            else:label[j]=21
    return label

class CpuGauge:
    def __init__(self,m,dec):
        self.stone=m.geom('stone').id
        self.labels=label_map(m)
        self.floors=set(np.flatnonzero(self.labels==-1))
        self.foot={m.geom(s+'_foot').id:22+i for i,s in enumerate(['left','right'])}
        self.out=np.zeros((1,dec,29),dtype=np.float32)
        self.force=torch.from_numpy(self.out)
        self.tmp=np.empty(6)
    def sense(self,m,d,k):
        for i,c in enumerate(d.contact):
            a,b=c.geom
            if a in self.floors or b in self.floors:
                j=self.foot.get(b if a in self.floors else a)
                if j is not None and c.efc_address>=0:
                    mj.mj_contactForce(m,d,i,self.tmp)
                    self.out[0,k,j]+=self.tmp[0]
                    self.out[0,k,j+5]+=self.tmp[0]*max(0.,-d.efc_vel[c.efc_address])
                    start=c.efc_address+1
                    self.out[0,k,j+2]+=self.tmp[0]*np.linalg.norm(d.efc_vel[start:start+2])
                continue
            if self.stone==a:g=b
            elif self.stone==b:g=a
            else: continue
            j=self.labels[g]
            if j>=0:
                mj.mj_contactForce(m,d,i,self.tmp)
                self.out[0,k,j]+=self.tmp[0]
                if j<18 and c.efc_address>=0:
                    start=c.efc_address+1
                    self.out[0,k,26]+=self.tmp[0]*np.linalg.norm(d.efc_vel[start:start+2])

def init_gpu_gauge(eng):
    from .wp_gauge import WarpGauge
    return WarpGauge(eng)
