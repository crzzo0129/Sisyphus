"""Motion priors contain joint references, never simulated base actuation.

Build locally after the kinematic seed experiments. The JSON contains just phase,
joint-space actions, and initial poses; no weights or robot meshes.
"""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
from .model import BASE, Scene, build, nominal, mj

def periodic(a,phase):
    f=(np.asarray(phase)%1)*len(a)
    i=np.floor(f).astype(int)
    blend=(f-i).reshape(-1,*([1]*(a.ndim-1)))
    return a[i%len(a)]*(1-blend)+a[(i+1)%len(a)]*blend

def R(q):
    return Rotation.from_quat(q[[4,5,6,3]]).as_matrix()

def prep():
    w=np.load(BASE/'gait_seed/outputs/seed_cycle.npz')
    a=np.load(BASE/'hand_reach/outputs/arm_lut2.npz')
    q=w['qpos_50hz'].copy()
    u=gaussian_filter1d(w['ctrl_mean_50hz'],.82,axis=0,mode='wrap')
    v=w['qvel_50hz'].copy()
    q[:,36]-=q[:,0]
    q[:,0]=0.
    q[:,39:]=[1.,0.,0.,0.]
    # Retain only the lower body timing from the slow dynamic solution.
    # Re-place the two feet by FK after changing pelvis pitch and both arms.
    p=w['phase_50hz'].reshape(-1)
    sm=w['w_foot'][::10]
    arms_phase=(p+.0475)%1.
    arm={k:periodic(a[k],arms_phase) for k in ('q','qdot','ctrl','dq','du','weight','palm')}
    m=build(Scene())
    d=mj.MjData(m)
    for i in range(len(q)):
        qi=q[i]
        beta=2*np.arctan2(qi[5],qi[3])
        diff=beta-.32
        qi[3:7]=[np.cos(.16),0,np.sin(.16),0]
        qi[[7,13]]+=diff
        u[i,[0,6]]+=diff
        qi[19:22]=[0,0,.26]
        qi[36:39]=[1.22,0,.720]
        qi[22:36]=arm["q"][i]
        d.qpos[:]=qi
        mj.mj_forward(m,d)
        fgs=[d.geom(s+'_foot') for s in ("left","right")]
        minz=min(g.xpos[2]-np.abs(g.xmat.reshape(3,3)[2])@m.geom(g.id).size for g in fgs)
        qi[2]-=minz+.00025
        d.qpos[:]=qi
        mj.mj_forward(m,d)
        t=d.body('torso_link').xpos
        delta=np.r_[qi[36:39]-t-a['r0'],Rotation.from_matrix(d.body('torso_link').xmat.reshape(3,3)@a['R0'].T).as_rotvec()]
        qi[22:36]=arm['q'][i]+arm['dq'][i]@delta
        u[i,15:]=arm['ctrl'][i]+arm['du'][i]@delta
        v[i,21:35]=arm["qdot"][i]
        v[i,35:]=[.18,0,0,0,.25,0]
        v[i,0]=.18
        v[i,3:6]=0
        v[i,18:21]=0
        d.qpos[:]=qi
        mj.mj_forward(m,d)
        closest=min([c.dist for c in d.contact if m.geom('stone').id in (c.geom1,c.geom2)]+[0.])
        qi[36]+=max(0,-closest-.00035)*1.25
    ret={'period':.88,'q':q,'u':u,'v':v,'foot':sm,'hand':arm['weight'],'palm':arm['palm']}
    fields=dict()
    for folder in ('','assisted/'):
        for k,val in json.loads((BASE/f'brace/outputs/{folder}stone_resets.json').read_text()).items():
            q0=np.array(val['qpos'])
            q0[36]-=q0[0]
            q0[0]=0
            t=np.array(val['torque'])
            u0=q0[7:36]+t/m.actuator_gainprm[:,0]
            fields[k]=dict(q=q0,u=u0,assisted=bool(folder))
    ret['braces']=fields
    def safe(x):
        if isinstance(x,np.ndarray): return x.round(7).tolist()
        if isinstance(x,dict): return {k:safe(v) for k,v in x.items()}
        return x
    Path(__file__).with_name("reference.json").write_text(json.dumps(safe(ret),separators=(',',':'))+'\n')
    for i in range(0,len(q),5):
        d.qpos[:]=q[i]
        mj.mj_forward(m,d)
        print(i,round(q[i,2],3),round(q[i,36],3),[round(d.geom(s+'_foot').xpos[2]-.008,3) for s in ('left','right')],
              sum('pad' in m.geom(c.geom1).name or 'pad' in m.geom(c.geom2).name for c in d.contact))
if __name__=='__main__':
    prep()
