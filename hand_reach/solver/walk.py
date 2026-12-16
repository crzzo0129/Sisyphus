"""Smooth periodic feet and hand motion targets in hill coordinates."""
from dataclasses import dataclass
from wbc import *

def phase_blend(t,h):
    u=min(1.,max(0.,.5+t/h))
    return smooth(u)

def swing_path(t,T,ds,side):
    j=math.floor(.5*(t/T+.5-side))
    center=(2*j+.5+side)*T
    rel=t-center
    if rel<-.5*(T+ds):
        swing_t=rel+T
        center-=2*T
    elif rel>.5*(T+ds):
        swing_t=rel-T
    else:
        return center,0.,phase_blend(T*.5-abs(rel),ds)
    u=min(1.,max(0.,.5+swing_t/(T-ds)))
    return center+2*T*smooth(u),64.*(u*(1-u))**3,0.

def clock(t,ramp):
    if t<=0:return 0.
    if t>=ramp:return t-.5*ramp
    u=t/ramp
    return ramp*u**4*(2.5-3*u+u*u)

@dataclass
class Walk(Gait):
    speed:float=.15
    step_t:float=.44
    double:float=.14
    foot_clear:float=.018
    hand_clear:float=.026
    sway:float=.016
    ramp:float=.56
    phase_delay:float=0.
    hand_ds:float=.14
    recover:float=1.
    heel:float=0.
    z_mod:float=0.
    x_mod:float=0.
    sway_phase:float=0.
    sphere_sway:float=0.
    stop_cycle:int=0

class Walker(Reference):
    def at(self,t):
        g,cfg=self.g,self.cfg
        u=clock(t-g.start,g.ramp)
        T=g.step_t
        if g.stop_cycle:
            duration=2*T*g.stop_cycle
            u-=clock(t-g.start-duration,g.ramp)
        s=u*g.speed
        omega=np.pi/T
        lateral_t=t-g.start-.5*g.ramp+g.sway_phase
        sway=g.sway*math.sin(omega*lateral_t)*phase_blend(lateral_t+.37,.48)
        if g.stop_cycle:
            sway*=phase_blend(duration-lateral_t+.37,.48)
        center=np.array([g.px+s+g.x_mod*math.sin(2*omega*u),sway,
                         g.pz+g.z_mod*math.cos(2*omega*u)])
        pelvisR=rotation_from_y(g.ang)
        yaw_sway=g.sphere_sway*math.sin(omega*lateral_t)*phase_blend(lateral_t+.37,.48)
        if g.stop_cycle:
            yaw_sway*=phase_blend(duration-lateral_t+.37,.48)
        ball=np.array([g.px+g.bx+s,yaw_sway,cfg.R-g.bpre])
        feet=np.array([[0.,g.fy,-g.zpre],[0.,-g.fy,-g.zpre]])
        palms=np.zeros((2,3))
        Wf=np.zeros(2)
        Wh=np.zeros(2)
        rot=np.zeros((2,3,3))
        phi_center=math.asin((g.hz-cfg.R)/math.sqrt(cfg.R*cfg.R-g.hy*g.hy))
        xy=math.sqrt(1-(g.hy/cfg.R)**2)
        for i in range(2):
            tc,h,Wf[i]=swing_path(u,T,g.double,i)
            feet[i,0]=tc*g.speed
            feet[i,2]+=g.foot_clear*h
            pc,hp,Wh[i]=swing_path(u-g.phase_delay,T,g.hand_ds,i)
            phi=phi_center+g.recover*g.speed*(u-g.phase_delay-pc)/cfg.R
            nx,ny,nz=xy*math.cos(phi),(2*i-1)*g.hy/cfg.R,-xy*math.sin(phi)
            normal=np.array([nx,ny,nz])
            palms[i]=ball-normal*(cfg.R-g.xpre+hp*g.hand_clear)
            tangent=np.array([-ny,nx,0])/math.sqrt(nx*nx+ny*ny)
            rot[i,:,0]=normal
            rot[i,:,1]=tangent
            rot[i,:,2]=np.array([-nz*tangent[1],nz*tangent[0],nx*tangent[1]-ny*tangent[0]])
        return center,pelvisR,ball,feet,palms,rot,Wf,Wh

def contact_metrics(m,d,pad_N=None,labels=None,sites=None,sole_metrics=None):
    if labels is None:
        labels=[m.geom(j).name for j in range(m.ngeom)]
    if sites is None:
        sites=[m.site(s+'_'+k).id for k in ('sole','palm') for s in SIDES]
    F=np.zeros((4,3)); M=np.zeros((4,3));active=[0,0]
    if sole_metrics is not None:
        vel6=np.empty((2,6))
        for i in range(2):
            mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_SITE,sites[i],vel6[i],0)
    cf=np.zeros(6)
    bad=[]
    for j,c in enumerate(d.contact):
        mj.mj_contactForce(m,d,j,cf)
        g1,g2=labels[c.geom1],labels[c.geom2]
        if cf[0]<1e-6:continue
        if g1=='floor' and g2=='ball' or g1=='ball' and g2=='floor':
            continue
        if g1=='floor' or g2=='floor':
            label=g2 if g1=='floor' else g1
            sign=1 if g1=='floor' else -1
            i=int(label.startswith('right'))
            if not label.endswith('_foot'):bad.append((label,cf[0]))
        elif g1=='ball' or g2=='ball':
            label=g2 if g1=='ball' else g1
            sign=1 if g1=='ball' else -1
            i=2+int(label.startswith('right'))
            if '_pad_' not in label:bad.append((label,cf[0]))
            active[i-2]+=int(cf[0]>.5)
            if pad_N is not None and '_pad_' in label:pad_N[i-2,int(label[-1])]+=cf[0]
        else:
            bad.append((g1+'/'+g2,cf[0]))
            continue
        f=sign*(c.frame.reshape(3,3).T@cf[:3])
        F[i]+=f
        x,y,z=c.pos-d.site_xpos[sites[i]]
        if sole_metrics is not None and i<2:
            v=vel6[i]
            vx=v[3]+v[1]*z-v[2]*y
            vy=v[4]+v[2]*x-v[0]*z
            sole_metrics[i,0]+=cf[0]
            sole_metrics[i,1]+=cf[0]*math.hypot(vx,vy)
        M[i,0]+=y*f[2]-z*f[1]
        M[i,1]+=z*f[0]-x*f[2]
        M[i,2]+=x*f[1]-y*f[0]
    return F,M,active,bad

def run(g=None,k=None,cfg=None,m=None,end=5.,stride=1,verbose=50,keep=False,initial_y=0.):
    g=g or Walk()
    cfg=cfg or Scene()
    m=m or make(cfg)
    ref=Walker(g,cfg)
    ctl=Controller(m,cfg,g,k,ref)
    d=ctl.init()
    if initial_y:
        # Rigid translation of robot and stone, preserving initial contacts.
        d.qpos[[1,37]]+=initial_y
        mj.mj_forward(m,d)
    x0=d.qpos[36]
    state=[]
    labels=[m.geom(j).name for j in range(m.ngeom)]
    sites=ctl.site_foot+ctl.site_hand
    start=time.time()
    if verbose:
        np.set_printoptions(precision=3,suppress=True)
        print('initial error',ctl.init_err,'q0',d.qpos[7:36].round(3))
        print('   time | xBall   Vb   dx err   yb    dx_p    yp       z   yaw   ang | Fz_left/right   Fx_l/r   fyL/R  | qperr max_viol ')
    for i in range(round(end/cfg.dt)):
        t=i*cfg.dt
        if i%stride==0:
            mj.mj_forward(m,d)
            d.ctrl[:]=ctl.action(d,t)
        if keep or verbose and i%verbose==0:
            mj.mj_forward(m,d)
            pad_N=np.zeros((2,7))
            sole_metrics=np.zeros((2,2))
            F,M,act,bad=contact_metrics(m,d,pad_N,labels,sites,sole_metrics)
            f=ctl.log
            if keep:
                state.append(dict(t=t,qpos=d.qpos.copy(),qvel=d.qvel.copy(),F=F,M=M,act=act,
                                  pad_N=pad_N,sole_metrics=sole_metrics,bad=sum(e[1] for e in bad),**f))
            if verbose and i%verbose==0:
                bb=d.qpos[36:39]
                base=d.qpos[:3]
                R=d.xmat[ctl.pelvis].reshape(3,3)
                ang,yaw=np.rad2deg([math.atan2(R[0,2],R[2,2]),math.atan2(R[1,0],R[0,0])])
                print(f'{t:6.3f} |{bb[0]-x0:6.3f} {d.qvel[35]:6.3f} {bb[0]-f["bref"][0]:6.3f} {bb[1]:6.3f} {base[0]-f["base"][0]:6.3f} {base[1]:7.3f} {base[2]:6.3f} {yaw:6.1f} {ang:6.1f} |{F[0,2]:4.0f} {F[1,2]:4.0f}  {F[2,0]:4.0f} {F[3,0]:4.0f}  {F[2,1]:4.0f} {F[3,1]:4.0f} |{f["err"]:7.2f} {f["viol"]:5.3f} {bad if bad else ""}')
        mj.mj_step(m,d)
        if d.qpos[2]<.48 or abs(d.qpos[1])>.26 or not np.isfinite(d.qpos).all():
            break
    if verbose:
        print('time',round(d.time,3),'progress',d.qpos[36]-x0,'wall',time.time()-start)
    return d,ctl,{k:np.asarray([s[k] for s in state]) for k in state[0]} if state else {}

if __name__=='__main__':
    d,ctl,s=run(keep=True)
    np.savez(OUT/'trial.npz',**s)
