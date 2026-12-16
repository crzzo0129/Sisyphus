"""Control-only relaunch after an intermediate stop on the steep section."""
from dataclasses import dataclass,asdict,replace
from pathlib import Path
import numpy as np
import mujoco as mj
import math,json,argparse
from steep_pause import Pause,StopReference,make,summarize,OUT,phase_blend
from walk import contact_metrics,swing_path
from ramp import interp_fields

@dataclass(frozen=True)
class Relaunch:
    support:float=40.
    sway_phase:float=0.
    sway_gain:float=1.
    y_aim:float=.55
    yaw_mix:float=9.
    x_weight:float=2.5
    body_y:float=0.
    early:float=0.
    ramp:float=.56
    lead_ramp:float=.25
    lead_onset:float=.025
    lead:float=0.
    body:float=0.
    yaw_boost:float=0.
    hand_lag:float=0.
    hand_overlap:float=.152
    press:float=.0
    base_gain:float=2.
    body_rate:float=10.
    z_force:float=.002
    first_right_y:float=0.
    first_left_y:float=0.
    first_right_x:float=0.
    first_left_x:float=0.
    capture_p:float=0.
    capture_v:float=0.
    capture_cap:float=.075
    capture_t:float=2.4
    restore:float=1.50
    restoration_width:float=1.15
    capture_band:float=0.
    band_start:float=1.8
    secondary_gain:float=1.
    bias_gain:float=8.
    y_damping:float=.1

def phase(t):
    return phase_blend(t+.025,.25)*(1.-phase_blend(t-1.5,1.15))

class Rest(StopReference):
    def travel(self,t):
        from ramp import clock
        value=super().travel(t)
        q=getattr(self,'opt',None)
        if q is None or q.ramp==self.a.ramp:return value
        v=t-self.a.start-self.restart
        if v<=0:return value
        # Recover the original clock after the initial two seconds, with
        # continuous position, velocity and acceleration at the joins.
        return (value+clock(v,q.ramp)-clock(v,self.a.ramp)
                +.5*(q.ramp-self.a.ramp)*phase_blend(v-1.65,1.7))

    def at(self,t):
        base,R,ball,feet,palms,rot,wf,wh=super().at(t)
        tau=t-self.a.start-self.restart
        if tau<-.68:return base,R,ball,feet,palms,rot,wf,wh
        g=self.b;p=self.opt
        env=1.-phase_blend(tau-1.3,1.25)
        if p.sway_gain!=1. or p.sway_phase or p.ramp!=g.ramp:
            a=tau-.5*g.ramp+g.sway_phase+(p.sway_phase-.5*(p.ramp-g.ramp))*env
            q=math.sin(math.pi/g.step_t*a)*phase_blend(a+.37,.48)*phase_blend(self.duration-self.restart-a+.37,.48)
            base[1]=g.sway*q*(1.+env*(p.sway_gain-1.))
        if p.body_y:
            u=phase_blend(tau+.12+p.early,.55)*(1.-phase_blend(tau-.50,.7))
            base[1]+=p.body_y*u
        if p.body or p.lead:
            u=phase(tau)
            base[0]+=p.body*u
            shift=p.lead*phase_blend(tau+p.lead_onset,p.lead_ramp)*(1.-phase_blend(tau-1.5,1.15))
            ball[0]+=shift;palms[:,0]+=shift
        if p.capture_p or p.capture_v:
            gain=phase_blend(tau-.33,.20)*(1.-phase_blend(tau-p.capture_t,.85))
            feet[:,1]+=gain*getattr(self,'landing',0.)
        if p.first_right_y or p.first_left_y or p.first_right_x or p.first_left_x:
            dt=self.travel(t)-self.first
            for i,(x,y) in enumerate(((p.first_left_x,p.first_left_y),(p.first_right_x,p.first_right_y))):
                center,_,_=swing_path(dt,g.step_t,g.double,i)
                count=(center/g.step_t-(.5-i))*.5
                gain=max(0.,1.-abs(count-1.))
                feet[i,0]+=gain*x
                feet[i,1]+=gain*y
        if p.hand_lag or p.press or p.hand_overlap!=g.hand_ds:
            dt=self.travel(t)-self.first
            alpha=phase_blend(dt-.04,.08)*env
            lag=p.hand_lag*alpha
            hds=g.hand_ds+alpha*(p.hand_overlap-g.hand_ds)
            z=self.cfg.R
            phi0=math.asin((g.hz-z)/math.sqrt(z*z-g.hy*g.hy))
            xy=math.sqrt(1.-(g.hy/z)**2)
            for i in (0,1):
                pc,hp,wh[i]=swing_path(dt-g.phase_delay-lag,g.step_t,hds,i)
                phi=phi0+g.recover*g.speed*(dt-g.phase_delay-pc)/z
                n=np.array([xy*math.cos(phi),(2*i-1)*g.hy/z,-xy*math.sin(phi)])
                T=np.array([-n[1],n[0],0.])/math.hypot(n[0],n[1])
                rot[i]=np.column_stack((n,T,np.cross(n,T)))
                palms[i]=ball-n*(z-g.xpre+hp*g.hand_clear-p.press*phase(tau)*wh[i])
        return base,R,ball,feet,palms,rot,wf,wh

def prepare(case,pa):
    sim,ext=make(case,pa)
    sim.ref=Rest(sim.plan,sim.surface,sim.nominal,sim.ref.a,sim.ref.b,pa)
    sim.ctl.ref=sim.ref
    sim.ref.opt=Relaunch()
    sim.start2=sim.ref.a.start+sim.ref.restart
    sim.default_changes=sim.kchanges
    sim.action_original=sim.action
    sim.action=lambda t:act(sim,t)
    return sim,ext

def set_control(sim,opt):
    sim.ref.opt=opt
    sim.ref.landing=0.
    sim.vars=[(k,getattr(sim.k1,k),end-getattr(sim.k1,k)) for k,end in
              [('support_N',opt.support),('lateral_aim',opt.y_aim),('yaw_mix',opt.yaw_mix),
               ('ball',opt.x_weight),('base_yaw',opt.yaw_boost),('base_xyz',opt.base_gain),
               ('robot_wn',opt.body_rate),('f_foot_z',opt.z_force),('bias_steer',opt.bias_gain),
               ('lateral_aim_d',opt.y_damping)] if end!=getattr(sim.k1,k)]
    sim.k=replace(sim.k0);sim.ctl.k=sim.k

def act(sim,t):
    if t>=sim.start2-.2:
        opt=sim.ref.opt
        if opt.capture_p or opt.capture_v:
            g=sim.ref.b
            t0=t-sim.start2-.5*g.ramp+g.sway_phase
            omega=math.pi/g.step_t
            y=g.sway*math.sin(omega*t0)
            v=g.sway*omega*math.cos(omega*t0)
            u=opt.capture_p*(sim.d.qpos[1]-y)+opt.capture_v*(sim.d.qvel[1]-v)
            if opt.capture_band or opt.secondary_gain!=1.:
                a=phase_blend(t-sim.start2-opt.band_start,1.2)
                u=np.sign(u)*max(0.,abs(u)-a*opt.capture_band)*(1.+a*(opt.secondary_gain-1.))
            sim.ref.landing=np.clip(u,-opt.capture_cap,opt.capture_cap)
        tau=t-sim.start2
        u=phase_blend(tau+.025,.25)*(1.-phase_blend(tau-opt.restore,opt.restoration_width))
        for key,a,delta in sim.vars:
            setattr(sim.k,key,a+u*delta)
        excludes={key for key,_,_ in sim.vars}
        sim.kchanges=[row for row in sim.default_changes if row[0] not in excludes]
    else:sim.kchanges=sim.default_changes
    return sim.action_original(t)

def cases(series):
    z=Relaunch()
    if series=='first':
        return [z]+[replace(z,support=h) for h in (58.,72.,85.)]+[
            replace(z,sway_phase=p,support=63.) for p in (-.055,-.028,.028,.055)]+[
            replace(z,sway_gain=w,support=63.) for w in (.6,1.35)]+[
            replace(z,lead=x,support=63.) for x in (.025,-.025)]+[
            replace(z,body=x,support=63.) for x in (.012,-.012)]+[
            replace(z,yaw_mix=y,support=63.) for y in (6.5,11.)]
    if series=='second':
        return [replace(z,body_y=y,sway_phase=w,support=s) for y,w,s in
              [(.012,0.,40.),(-.012,0.,40.),(.025,0.,40.),(.04,0.,40.),
               (.025,.08,50.),(.04,.08,50.),(.015,.12,50.)]]+[
            replace(z,ramp=r,support=46.) for r in (.32,.43,.68,.8,1.,1.2)]+[
            replace(z,sway_phase=p) for p in (.08,.12,.15)]
    if series=='third':
        return [replace(z,lead=x,support=s) for s in (40.,56.) for x in (.006,.010,.014,.018,.022)]+[
            replace(z,lead=x,lead_ramp=.52,support=46.) for x in (.014,.025,.04)]
    if series=='fourth':
        return [replace(z,hand_lag=d) for d in (-.045,-.025,.025,.05,.075,.095)]+[
            replace(z,hand_overlap=d) for d in (.12,.175,.2)]+[
            replace(z,press=x,support=48.) for x in (.003,.008,.016,.032)]
    if series=='gain':
        return [replace(z,base_gain=b,body_rate=w,x_weight=x,z_force=f) for b,w,x,f in [
            (3.,10.,2.5,.002),(5.,10.,2.5,.002),(1.,10.,2.5,.002),
            (2.,13.,2.5,.002),(2.,16.,2.5,.002),(2.,8.,2.5,.002),
            (2.,10.,1.,.002),(2.,10.,4.,.002),(2.,10.,6.,.002),
            (2.,10.,2.5,.01),(2.,10.,2.5,.04),(2.,10.,2.5,.10)]]
    if series=='feet':
        return [replace(z,first_right_y=y,first_left_y=w,first_right_x=x)
                for y,w,x in [(-.025,0.,0.),(-.05,0.,0.),(.025,0.,0.),(.05,0.,0.),
                              (0.,-.04,0.),(-.025,-.025,0.),(-.02,.02,0.),(.02,-.02,0.),
                              (0.,0.,-.04),(0.,0.,.04),(-.025,-.02,-.02),(-.025,-.02,.02)]]
    if series=='catch':
        return [replace(z,capture_p=kp,capture_v=kv,support=48.,press=.008) for kp,kv in
               [(.5,.06),(.75,.12),(1.,.15),(1.2,.2),(.6,.2),(1.,.08),(1.5,.10),(.3,.3)]]+[
            replace(z,first_right_y=y,support=48.,press=.008,first_left_y=x)
            for y,x in [(-.022,0.),(-.028,.005),(-.032,.008),(-.023,-.006)]]
    if series=='rotation':
        base=replace(z,capture_p=.75,capture_v=.12,capture_t=3.)
        return [replace(base,yaw_mix=y,support=s,press=x)
                for y,s,x in [(6.,45.,0.),(4.,45.,0.),(2.,45.,0.),(.2,45.,0.),
                              (6.,56.,.004),(4.,56.,.004),(2.,56.,.004),
                              (5.,52.,.008),(5.,64.,0.),(3.,64.,0.)]]
    if series=='moderate':
        base=replace(z,capture_p=.75,capture_v=.12,capture_t=3.)
        return [replace(base,yaw_mix=y,support=s,press=x,restore=r)
                for y,s,x,r in [(6.5,45.,0.,1.5),(7.,45.,0.,1.5),(7.5,45.,0.,1.5),(8.,45.,0.,1.5),
                              (6.,45.,0.,.85),(6.5,46.,0.,.95),(7.,45.,0.,.95),
                              (7.,48.,.003,1.15),(7.5,48.,.004,1.25)]]
    if series=='long':
        base=replace(z,capture_p=.75,capture_v=.12,support=45.,capture_t=10.45)
        return [replace(base,yaw_mix=y,restore=r,capture_t=c)
                for y,r,c in [(6.5,1.5,10.45),(7.,1.5,10.45),(6.5,10.,10.45),(7.,10.,10.45),
                              (6.5,5.,7.),(7.,5.,7.),(6.5,3.5,4.5),(7.,3.5,4.5)]]
    if series=='release':
        base=cases('long')[1]
        return [replace(base,capture_t=t) for t in (10.45,9.5,9.8,10.0,10.2,10.6,10.9,11.2)]
    if series=='deadband':
        base=replace(z,capture_p=.75,capture_v=.12,support=45.,capture_t=10.45)
        return [replace(base,yaw_mix=y,restore=r,capture_band=d,secondary_gain=k,band_start=t)
                for y,r,d,k,t in [(6.5,1.5,.026,1.,1.8),(7.,1.5,.026,1.,1.8),
                    (6.5,10.,.026,1.,1.8),(7.,10.,.026,1.,1.8),
                    (6.5,2.,.018,1.5,2.5),(7.,2.,.018,1.5,2.5),
                    (6.5,5.,.018,.75,1.5),(7.,5.,.018,.75,1.5)]]
    raise KeyError(series)

def branch(source,name,series,span=3.2,offset=-.72,indices=None):
    meta=json.loads((OUT/(source+'.json')).read_text())
    sim,ext=prepare(meta['parent_case'],Pause(**meta['pause']))
    path=OUT/(name+'.jsonl')
    m=sim.m;dt=sim.scene.dt
    i0=round((sim.start2+offset)/dt)
    end=round((sim.start2+span)/dt)
    logs=np.load(OUT/(source+'.npz'))
    q,v,u=logs['qpos'][i0],logs['qvel'][i0],logs['ctrl'][i0-1]
    with path.open('x',encoding='utf8') as result:
        for index,p in enumerate(cases(series)):
            if indices is not None and index not in indices:continue
            set_control(sim,p)
            sim.d=d=mj.MjData(m)
            d.qpos[:]=q;d.qvel[:]=v;d.ctrl[:]=u;d.time=i0*dt
            mj.mj_forward(m,d)
            load=[];feet=[];bad=[];pose=[];vel=[]
            for j in range(i0,end):
                t=j*dt
                mj.mj_forward(m,d)
                d.ctrl[:]=sim.action(t)
                mj.mj_forward(m,d)
                pad=np.zeros((2,9));foot=np.zeros((2,2))
                *_,extra=contact_metrics(m,d,pad,sim.labels,sim.sites,foot)
                load.append(pad.sum(1).max());feet.append(foot[:,0].sum())
                bad.append(sum(f[1] for f in extra))
                pose.append(d.qpos.copy());vel.append(d.qvel.copy())
                mj.mj_step(m,d)
                if abs(d.qpos[1])>.28 or sim.ref.local(d.qpos[:3])[2]<.47:break
            Q=np.array(pose);V=np.array(vel)
            lim=np.minimum(Q[:,7:36]-m.jnt_range[1:30,0],m.jnt_range[1:30,1]-Q[:,7:36])
            x=Q[:,36]
            values=dict(index=index,settings=asdict(p),end=j*dt-sim.start2,x=float(x[-1]-x[0]),
                       y=float(Q[-1,37]),root_y=float(Q[-1,1]),vy=float(V[-1,36]),
                       y_abs=float(abs(Q[:,37]).max()),min_N=float(min(load)),min_feet=float(min(feet)),
                       peak_feet=float(max(feet)),extra=float(max(bad)),q_margin=float(lim.min()),
                       backward=float((np.maximum.accumulate(x)-x).max()),end_speed=float(np.mean(V[-80:,35])),
                       peak_last_half=float(np.linalg.norm(V[-250:,35:38],axis=1).max()))
            for label,arr in [('weak_palm',load),('weak_foot',feet)]:
                idx=np.flatnonzero(np.array(arr)<10.)
                values[label+'_count']=int(len(idx))
                values[label+'_first']=float((idx[0]+i0)*dt-sim.start2) if len(idx) else None
                values[label+'_last']=float((idx[-1]+i0)*dt-sim.start2) if len(idx) else None
            result.write(json.dumps(values)+'\n');result.flush()
            print(index,*[round(values[k],4) for k in ('end','x','y','root_y','min_N','min_feet','extra','q_margin','backward')],flush=True)

def run(name,series,index,base='18',pause=Pause()):
    sim,ext=prepare(base,pause)
    opt=cases(series)[index]
    set_control(sim,opt)
    trace=sim.run()
    meta=sim.save(name,trace)
    meta.update(pause=asdict(pause),extension=asdict(ext),parent_case=base,relaunch=asdict(opt))
    (OUT/(name+'.json')).write_text(json.dumps(meta,indent=2),encoding='utf8')
    return summarize(name)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('series');p.add_argument('name')
    p.add_argument('--index',type=int,default=0)
    p.add_argument('--probe-source')
    p.add_argument('--span',type=float,default=3.2)
    p.add_argument('--offset',type=float,default=-.72);p.add_argument('--indices',type=int,nargs='+')
    a=p.parse_args()
    if a.probe_source:branch(a.probe_source,a.name,a.series,a.span,a.offset,a.indices)
    else:run(a.name,a.series,a.index)
