"""Measure actual foot rotation in air versus on ground."""
from turn_control import *

def segments(active):
    ab=np.diff(np.r_[0,np.asarray(active,int),0])
    return zip(np.flatnonzero(ab==1),np.flatnonzero(ab==-1))

def maxima(x):
    return np.max(np.abs(x),axis=0)

def summarize(name,save=True):
    with np.load(OUT/(name+'.npz')) as a:
        z={k:a[k] for k in a.files}
    t=z['t'];q=z['qpos'];v=z['qvel'];f=z['foot'];s=z['sole'];r=z['fr'];p=z['pressure']
    theta=asyaw(r)
    B=asyaw(z['inv'])
    body=asyaw(np.array([matrix(y) for y in q[:,3:7]]))
    dyn=json.loads(str(z['task']))
    m,d,_=make_turn(Task(**dyn))
    lo,hi=m.actuator_ctrlrange.T
    err=np.minimum(z['ctrl']-lo,hi-z['ctrl'])
    sat={m.joint(i+1).name:float(np.mean(x<1e-7)) for i,x in enumerate(err.T) if min(x)<1e-7}
    results={}
    for j,k in enumerate(('left','right')):
        loaded=f[:,j,2]>20.
        swing=(f[:,j,2]<1.)&(s[:,j,2]>.004)
        up=[(a,b) for a,b in segments(swing) if b-a>=10]
        drift=[]
        for a,b in segments(loaded):
            if b-a<10:continue
            pos=s[a:b,j,:2]
            drift.append(dict(start=t[a],stop=t[b],drift_mm=1000*np.linalg.norm(pos-pos[0],axis=1).max(),
                      heading_drift=float(np.ptp(theta[a:b,j]))))
        results[k]=dict(lift_intervals=[dict(start=t[a],stop=t[b],heading_deg=[theta[a,j],theta[b-1,j]],
                 height_mm=1e3*s[a:b,j,2].max()) for a,b in up],
            loaded_stance=drift,foot_initial=s[0,j],foot_final=s[-1,j],yaw_deg=[theta[0,j],theta[-1,j]],
            terminal_pressure=f[-200:,j,2].mean(),peak_fz=f[:,j,2].max())
    out=dict(duration=t[-1],saturation=sat,range_margin=np.min(np.minimum(q[:,7:36]-lo,hi-q[:,7:36])),
        pelvis_deg=[body[0],body[-1]],torso_deg=[B[0],B[-1]],ball_peak_mm=maxima(q[:,36:39]-q[0,36:39])*1000,
        low=float(p.sum(axis=1).min()),palm_patches_min=int(np.sum(p>.25,axis=1).min()),feet=results)
    if save:dump(OUT/(name+'_steps.json'),out)
    print(name,[[round(w,1) for w in results[k]['yaw_deg']] for k in results],'qmargin',round(out['range_margin'],4),
          'sat',[(k,round(v,3)) for k,v in sat.items()],'min patches',out['palm_patches_min'])
    for k,r in results.items():
        print(k,'final mm',np.round(1000*r['foot_final'],1),'lift',[(round(float(u['start']),2),round(float(u['stop']),2),np.round(u['heading_deg'],1),round(float(u['height_mm']),1)) for u in r['lift_intervals']],
              'skid',[(round(float(w['start']),2),round(float(w['drift_mm']),1),round(w['heading_drift'],2)) for w in r['loaded_stance']])
    return out
if __name__=='__main__':
    for name in sys.argv[1:]:summarize(name)
