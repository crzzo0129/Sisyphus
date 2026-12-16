"""Frozen feedback evaluation across starts and physical loads.

Every point is a separate physical rollout from rest, including both pivot
steps, contact transfers, uphill walk and braking. No gain refitting, plant
resets or state corrections are applied during a rollout.
"""

from run_clearance import *

def policy(key='rightonly'):
    s,sv,_=prepared(key)
    return s,sv

class Sweep:
    def __init__(self,control=None,**kw):
        self.base,self.sv=policy(**kw) if control is None else control
        self.last=None
    def setup(self,mass,slope):
        if self.last==(mass,slope):return self.a
        s=copy.copy(self.base)
        s.task=replace(s.task,mass=mass,slope=slope)
        s.m,s.d,s.geoms=make_turn(s.task,True)
        s.fd=mj.MjData(s.m)
        self.a=s
        self.last=(mass,slope)
        return s
    def test(self,dy=-6.5,mass=20.,slope=10.,end=None,hook=None,verify=None,show=True,gaps=True):
        a=self.setup(mass,slope);m=a.m
        d=a.d=mj.MjData(m)
        d.qpos[:],d.qvel[:]=a.x0
        d.qpos[37]=dy*.001
        qinit=d.qpos.copy()
        cuts=a.cuts
        allowed={m.geom('left_pad_'+str(i)).id for i in range(9)}
        allowed.update(m.geom(i).id for i in ('chest_pad','back_guard','right_shoulder_roll_link','right_shoulder_yaw_link'))
        sole=set(a.feet);bf={a.floor,a.ball}
        probe=[(m.geom(i).id,m.geom(j).id) for i,j in [('right_hip_roll_link','right_palm'),('right_hip_pitch_link','right_palm'),
            ('right_hip_roll_link','right_pad_8'),('left_hip_roll_link','left_palm'),('torso_link','left_wrist_roll_link')]]
        dist_min=np.full(len(probe),.02)
        torque=m.jnt_actfrcrange[1:30,1]
        nt=a.N if end is None else min(end,a.N)
        n=nt*a.k;k=0
        pressure=np.zeros(n)
        fz=np.zeros((n,2))
        low=np.zeros(n);tau=np.zeros(n);aux=np.zeros(n)
        sphere=np.zeros((n,3))
        pose=np.zeros(n);peak=0.
        F=np.empty(6)
        sat=0
        ext=False
        last=np.empty(3)
        for i in range(nt):
            e=residual(m,d.qpos,d.qvel,a.q[i],a.v[i])
            du=a.feed[i]-a.K[i]@e
            if hook:du+=hook(a,i,e)
            d.ctrl[:]=np.clip(a.u[i]+du,a.low,a.high)
            if i<cuts[1]:a.control(i,self.sv)
            if np.minimum(d.ctrl-a.low,a.high-d.ctrl).min()<1e-6:sat+=1
            for j in range(a.k):
                mj.mj_step(m,d)
                for h,c in enumerate(d.contact):
                    l,r=c.geom
                    if l==a.floor or r==a.floor:
                        o=r if l==a.floor else l
                        if o==a.ball:continue
                        mj.mj_contactForce(m,d,h,F)
                        if o in sole:fz[k,int(o==a.feet[1])]+=F[0]
                        else:aux[k]+=F[0]
                    elif l==a.ball or r==a.ball:
                        o=r if l==a.ball else l
                        mj.mj_contactForce(m,d,h,F)
                        pressure[k]+=F[0]
                        if o not in allowed:aux[k]+=F[0]
                    else:
                        mj.mj_contactForce(m,d,h,F)
                        aux[k]+=F[0]
                if np.any(d.qfrc_applied) or np.any(d.xfrc_applied):ext=True
                low[k]=np.minimum(d.qpos[7:36]-a.low,a.high-d.qpos[7:36]).min()
                tau[k]=np.max(abs(d.qfrc_actuator[6:35])/torque)
                sphere[k]=d.qpos[36:39]
                M=d.xmat[a.torso].reshape(3,3)
                pose[k]=np.arctan2(M[1,0],M[0,0])
                k+=1
            if gaps:
                for z,(x,y) in enumerate(probe):
                    dist_min[z]=min(dist_min[z],mj.mj_geomDistance(m,d,x,y,.02,None))
            if abs(e[2])>.18 or abs(e[1])>.22 or np.linalg.norm(e[3:6])>.85 or abs(e[35])>.40:break
        if verify:
            with np.load(OUT/(verify+'.npz')) as z:
                assert np.array_equal(z['qpos'][k],d.qpos)
                assert np.array_equal(z['qvel'][k],d.qvel)
                assert np.allclose(z['pressure'][:k].sum(axis=1),pressure[:k],atol=1e-8)
        z=pressure[:k];s=sphere[:k]
        stop=s[max(0,k-250):]
        bad=z<5.
        free=z<1e-7
        off=(aux[:k]>1e-6)
        motion=s[-1]-qinit[36:39]
        rv=np.degrees(np.unwrap(pose[:k]))
        angles=asyaw(d.geom_xmat[a.feet].reshape(1,2,3,3))[0]
        feet=np.degrees(np.arccos(np.clip(np.cos(np.radians(angles)),-1.,1.)))
        min_support=np.min(fz[:k].sum(axis=1))
        findings=dict(dy_mm=dy,mass_kg=mass,slope=slope,ticks=k,steps_target=n,duration=k*a.dt,
          success=False,external=ext,force_min=np.min(z),force_max=np.max(z),low_steps=np.count_nonzero(bad),
          first_low_s=float(np.argmax(bad)*a.dt) if np.any(bad) else None,free_ms=2*np.count_nonzero(free),max_free_ms=2*longest(free),
          impulse_other_Ns=np.sum(aux[:k])*a.dt,min_margin=np.min(low[:k]),tau_ratio=np.max(tau[:k]),
          sat=sat/(i+1),foot_min_N=min_support,foot_peak_N=np.max(fz[:k]),
          dx_m=motion[0],dy_net_mm=motion[1]*1e3,dy_peak_mm=max(abs(s[:,1]-qinit[37]))*1e3,
          end_speed_mm_s=np.linalg.norm(d.qvel[35:38])*1e3,tail_span_mm=np.ptp(stop[:,:2],axis=0)*1000.,
          final_heading_deg=rv[-1],feet_abs_deg=feet,right_mm_20ms=np.min(dist_min[:3])*1e3,left_mm_20ms=np.min(dist_min[3:])*1e3)
        r=findings
        reasons=[]
        if k<n:reasons.append('tracking')
        if np.any(bad):reasons.append('pressure')
        if ext or r['impulse_other_Ns']>1e-7:reasons.append('contact')
        if min_support<20.:reasons.append('support')
        if r['min_margin']<0. or r['tau_ratio']>1.00001:reasons.append('limit')
        if np.min(dist_min)<0.:reasons.append('clearance')
        if end is None:
            if r['dx_m']<3. or np.min(feet)<170.:reasons.append('progress')
            if r['end_speed_mm_s']>5.:reasons.append('stop')
        r['failures']=reasons
        r['success']=not reasons
        if show:
            print(f"Y {dy:+.2f} M {mass:.2f} S {slope:.2f} t {r['duration']:.2f} N {min(z):.1f}-{max(z):.1f} free {r['free_ms']}ms margin {r['min_margin']:.3f} dx {motion[0]:.3f} speed {r['end_speed_mm_s']:.2f} R/L {r['right_mm_20ms']:.1f}/{r['left_mm_20ms']:.1f}",','.join(reasons) or 'pass',flush=True)
        return r

def table(group,name=None,settings=None,points=None,**kwargs):
    if name is None:name='wide_'+group
    if points is None:
        points={
         'y':[dict(dy=d) for d in [-6.5,-6.,-7.,-5.5,-7.5,-5.,-8.,-4.5,-8.5,-4.,-9.,-3.,-10.,-2.,-11.,0.,-12.]],
         'mass':[dict(mass=d) for d in [20.,19.9,20.1,19.75,20.25,19.5,20.5,19.25,20.75,19.,21.,18.5,21.5,18.,22.,25.,30.]],
         'slope':[dict(slope=d) for d in [10.,9.9,10.1,9.75,10.25,9.5,10.5,9.,11.,12.]],
        }[group]
    sim=Sweep(**(settings or {}))
    out=[]
    for opts in points:
        r=sim.test(**opts,**kwargs)
        out.append(r)
        dump(OUT/(name+'.json'),out)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('groups',nargs='*',default=['y','mass','slope'])
    p.add_argument('--case',choices=['rightonly','clearance'],default='rightonly')
    opts=p.parse_args()
    pair=policy(opts.case)
    for group in opts.groups:
        rows=table(group,name=opts.case+'_'+group,settings=dict(control=pair))
        print(group,sum(int(r['success']) for r in rows),'/',len(rows))
