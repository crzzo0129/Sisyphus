"""One-variable sweeps for loaded turns that begin in dual-palm contact.

Use the nominal policy for every rollout. Only the physical setup changes.
"""
from run_long import *
from run_turn_scan import OFFSETS, Sweep

class EntryScan(Sweep):
    def __init__(self,key):
        self.spec=load_case(key)
        super().__init__(control=build_long(self.spec))
        self.ids=[[self.base.m.geom(side+'_pad_'+str(i)).id for i in range(9)] for side in ('left','right')]

    def evaluate(self,dy_mm=0.,dm=0.,ds=0.):
        b=self.base
        a=self.setup(b.task.mass+dm,b.task.slope+ds)
        m=a.m
        d=a.d=mj.MjData(m)
        d.qpos[:],d.qvel[:]=b.x0
        d.qpos[37]+=dy_mm*.001
        origin=d.qpos[36:39].copy()
        allowed=set(sum(self.ids,[]))
        allowed.update(m.geom(name).id for name in ('chest_pad','back_guard','right_shoulder_roll_link','right_shoulder_yaw_link'))
        left=set(self.ids[0]);right=set(self.ids[1])
        sole=set(a.feet)
        probes=[('right_hip_roll_link','right_palm'),('right_hip_pitch_link','right_palm'),
            ('right_hip_roll_link','right_pad_8'),('left_hip_roll_link','left_palm'),('torso_link','left_wrist_roll_link'),
            ('chest_pad','left_shoulder_yaw_link'),('torso_link','left_shoulder_yaw_link'),('left_palm','right_palm'),
            ('left_hip_yaw_link','right_hip_yaw_link'),('left_foot','right_foot')]
        ids=[(m.geom(x).id,m.geom(y).id) for x,y in probes]
        clear=np.full(len(ids),.02)
        n=a.N*a.k
        loads=np.zeros((n,5))
        x=np.empty((n,3));yaw=np.zeros(n)
        margins=np.empty(n);tau=np.empty(n)
        F=np.empty(6)
        k=0;external=False
        for i in range(a.N):
            e=residual(m,d.qpos,d.qvel,a.q[i],a.v[i])
            du=a.feed[i]-a.K[i]@e
            d.ctrl[:]=np.clip(a.u[i]+du,a.low,a.high)
            a.control(i,self.sv)
            for j in range(a.k):
                mj.mj_step(m,d)
                for h,c in enumerate(d.contact):
                    l,r=c.geom
                    if l==a.floor or r==a.floor:
                        o=r if l==a.floor else l
                        if o==a.ball:continue
                        mj.mj_contactForce(m,d,h,F)
                        loads[k,3 if o in sole else 4]+=F[0]
                    elif l==a.ball or r==a.ball:
                        o=r if l==a.ball else l
                        mj.mj_contactForce(m,d,h,F)
                        loads[k,0]+=F[0]
                        if o in left:loads[k,1]+=F[0]
                        elif o in right:loads[k,2]+=F[0]
                        elif o not in allowed:loads[k,4]+=F[0]
                    else:
                        mj.mj_contactForce(m,d,h,F)
                        loads[k,4]+=F[0]
                if np.any(d.qfrc_applied) or np.any(d.xfrc_applied):external=True
                margins[k]=np.minimum(d.qpos[7:36]-a.low,a.high-d.qpos[7:36]).min()
                tau[k]=np.max(abs(d.qfrc_actuator[6:35])/a.limits)
                x[k]=d.qpos[36:39]
                yaw[k]=np.arctan2(d.xmat[a.torso,3],d.xmat[a.torso,0])
                k+=1
            for z,(one,two) in enumerate(ids):
                clear[z]=min(clear[z],mj.mj_geomDistance(m,d,one,two,.02,None))
            if abs(e[2])>.18 or abs(e[1])>.22 or np.linalg.norm(e[3:6])>.85 or abs(e[35])>.4:break
        move=x[k-1]-origin
        F,L,R,G,extra=loads[:k].T
        feet=np.degrees(np.arccos(np.clip(d.geom_xmat[a.feet,0]/np.hypot(d.geom_xmat[a.feet,0],d.geom_xmat[a.feet,3]),-1.,1.)))
        end=min(k,a.cuts[0]*a.k)
        r=dict(offsets=[dy_mm,dm,ds],ticks=k,duration=k*a.dt,force_min=np.min(F),force_max=np.max(F),
           first_low_s=np.argmax(F<5.)*a.dt if np.any(F<5.) else None,free_ms=2*np.count_nonzero(F<1e-7),
           max_free_ms=2*longest(F<1e-7),impulse_other_Ns=extra.sum()*a.dt,external=external,foot_min_N=np.min(G),
           min_margin=np.min(margins[:k]),tau_ratio=np.max(tau[:k]),dx_m=move[0],dy_net_mm=move[1]*1000.,
           end_speed_mm_s=np.linalg.norm(d.qvel[35:38])*1e3,final_heading_deg=np.degrees(np.unwrap(yaw[:k])[-1]),
           feet_abs_deg=feet,clearance_mm_20ms=clear.min()*1e3,nearest_pair=probes[np.argmin(clear)],
           approach_dx_mm=(x[end-1,0]-origin[0])*1000.,dual_load_s=np.sum((L>5.)&(R>5.))*a.dt,
           dual_fraction_entry=np.mean((L[:end]>5.)&(R[:end]>5.)))
        bad=[]
        if k<n:bad.append('tracking')
        if r['force_min']<5.:bad.append('pressure')
        if external or r['impulse_other_Ns']>1e-7:bad.append('contact')
        if r['foot_min_N']<20.:bad.append('support')
        if r['min_margin']<0. or r['tau_ratio']>1.00001:bad.append('limit')
        if np.min(clear)<0.:bad.append('clearance')
        if r['dual_fraction_entry']<.99 or r['approach_dx_mm']<self.spec.get('minimum_approach_mm',-np.inf):bad.append('entry')
        if r['dx_m']*1000.<self.spec['target_distance_mm'] or np.min(feet)<170. or abs(r['final_heading_deg']-180.)>6.:bad.append('progress')
        pos=np.r_[origin[0],x[:k,0]]
        r['rollback_mm']=np.max(np.maximum.accumulate(pos)-pos)*1000.
        if r['rollback_mm']>=self.spec['maximum_rollback_mm']:bad.append('rollback')
        if r['end_speed_mm_s']>5.:bad.append('stop')
        r['failures']=bad
        r['success']=not bad
        return r

def scan(key='long30',groups=None):
    t=EntryScan(key);records={};nominal=None
    for i,(group,offsets) in enumerate(OFFSETS.items()):
        if groups and group not in groups:continue
        rows=records[group]=[]
        for value in offsets:
            delta=[0.,0.,0.];delta[i]=value
            if value==0. and nominal is not None:r=nominal
            else:r=t.evaluate(*delta)
            if value==0.:nominal=r
            rows.append({**r,'offset':value})
            print(key,group,value,round(r['dx_m'],5),'pass' if r['success'] else ','.join(r['failures']),flush=True)
            dump(OUT/(key+'_long_scan.json'),records)
        print(group,sum(int(row['success']) for row in rows),'/',len(rows),flush=True)
    return records

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case',nargs='?',default='long30')
    args=parser.parse_args()
    scan(args.case)
