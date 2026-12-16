"""True MuJoCo rollouts. Saves state and target commands at every physics tick.

Each t[i], qpos[i], qvel[i] is pre-step. ctrl[i] is applied for that step.
Arrays include a terminal sample with duplicated last control. Forces, COP,
slip etc. have one fewer sample, matching the number of simulation steps.
"""
from cycle_track import *
from collections import Counter
from audit import self_clearance
import csv

class Trace:
    def __init__(self,s):
        self.rows=[]
        self.ctrl=[]
        self.stats=[]
        self.impulse=Counter()
        self.s=s
        m=s.m
        self.names=[m.geom(i).name for i in range(m.ngeom)]
        self.limits=m.jnt_actfrcrange[1:30,1].copy()
        self.qlim=m.jnt_range[1:30].copy()
        self.feet={int(k):n for n,k in enumerate(s.feet)}
        self.cf=np.empty(6)
        self.vel=np.empty(6)
        self.torso=m.body('torso_link').id
        self.com=m.body('pelvis').id
        self.ground=s.floor
        self.ball=s.ball
        self.foot_sizes=m.geom_size[s.feet].copy()
        self.dt=s.dt

    def __call__(self,s,i,init):
        m,d=s.m,s.d
        if init:
            if not self.rows:self.rows.append((d.time,d.qpos.copy(),d.qvel.copy()))
            return
        self.ctrl.append(d.ctrl.copy())
        p=self.rows[-1][1];v=self.rows[-1][2]
        self.rows.append((d.time,d.qpos.copy(),d.qvel.copy()))
        assert not d.qfrc_applied.any() and not d.xfrc_applied.any()
        f=np.zeros((2,3));slip=np.zeros(2)
        ends=np.zeros((2,2)) # heel and toe normal force, per loaded sole
        cop=np.zeros((2,2)) # first moment divided by total normal force below
        torso_cp=np.zeros(3)
        fn=np.zeros(4) # chest, left palm, right palm, other
        loads=np.zeros((2,9))
        zball=np.zeros(3); fball=np.zeros(3)
        ff=0.;selfc=0.;ballpen=0.
        sole=d.geom_xpos[s.feet].copy()
        xyz=d.geom_xmat[s.feet].reshape(2,3,3)
        min_z=sole[:,2]-np.sum(abs(xyz[:,2])*self.foot_sizes,axis=1)
        sole-=.008*xyz[:,:,2]
        vfoot=np.empty((2,6))
        for j,geom in enumerate(s.feet):
            mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_GEOM,geom,vfoot[j],0)
        for j,c in enumerate(d.contact):
            a,b=int(c.geom1),int(c.geom2)
            if c.efc_address<0:continue
            mj.mj_contactForce(m,d,j,self.cf)
            world=self.cf[:3]@c.frame.reshape(3,3)
            norm=self.cf[0]
            if self.ball in (a,b):
                other=b if self.ball==a else a
                applied=world if b==self.ball else -world
                if other==self.ground:
                    zball+=applied
                    continue
                name=self.names[other]
                tag={'chest_pad' if s.p.vest else s.p.contact_geom:0,'left_palm':1,'right_palm':2}.get(name,3)
                if '_pad_' in name:
                    tag=1 if name.startswith('left_') else 2
                    loads[tag-1,int(name[-1])]+=norm
                fn[tag]+=norm
                if tag==0:
                    torso_cp+=norm*(c.pos-d.xpos[self.torso])@d.xmat[self.torso].reshape(3,3)
                self.impulse[name]+=norm*self.dt
                fball+=applied
                ballpen=min(ballpen,c.dist)
            elif self.ground in (a,b):
                other=b if self.ground==a else a
                force=world if b==other else -world
                if other in self.feet:
                    n=self.feet[other]
                    f[n]+=force
                    delta=c.pos-d.geom_xpos[other]
                    local=delta@xyz[n]
                    cop[n]+=norm*local[:2]
                    ends[n,int(local[0]>0.)]+=norm
                    av=vfoot[n,:3]
                    vx=vfoot[n,3]+av[1]*delta[2]-av[2]*delta[1]
                    vy=vfoot[n,4]+av[2]*delta[0]-av[0]*delta[2]
                    slip[n]+=math.hypot(vx,vy)*norm
                else:ff+=norm
            else:selfc+=norm
        torso=d.xmat[self.torso].reshape(3,3)
        n0=torso[:,2]
        angle=math.atan2(n0[0],n0[2])-s.c.case.theta
        tau=d.qfrc_actuator[6:35].copy()
        motion=matrix(p[39:43])@v[38:41]
        bottom=v[35:37]+R*np.array([-motion[1],motion[0]])
        self.stats.append(dict(fn=fn,pad_load=loads,fball=fball,ground_ball=zball,grf=f,slip=slip,sole=sole,
                         ends=ends,cop=cop/np.maximum(ends.sum(axis=1)[:,None],1.e-6),
                         torso_cp=torso_cp/max(fn[0],1.e-6),
                         foot_z=min_z,nonfoot=ff,self_contact=selfc,penetration=ballpen,
                         bottom=bottom,omega=motion,torso=angle,com=d.subtree_com[self.com].copy(),
                         torque=tau))

    def arrays(self):
        t,qpos,qvel=map(np.stack,zip(*self.rows))
        ctrl=np.vstack(self.ctrl+[self.ctrl[-1]])
        info={k:np.stack([a[k] for a in self.stats]) for k in self.stats[0]}
        return dict(t=t,qpos=qpos,qvel=qvel,ctrl=ctrl,**info)

    def report(self,a=None):
        if a is None:a=self.arrays()
        q=a['qpos'];v=a['qvel'];u=a['ctrl'];dt=self.dt
        f=a['grf'];t=a['t'];N=len(t)-1
        fn=a['fn'];G=f[:,:,2]
        dur=t[-1];dx=q[-1,36]-q[0,36]
        mass=self.s.c.case.mass
        angle=self.s.c.case.slope
        margin=np.minimum(q[:,7:36]-self.qlim[:,0],self.qlim[:,1]-q[:,7:36])
        worst_margin=np.argmin(np.min(margin,axis=0))
        stance=G>30.
        samples=stance.sum(axis=1)
        sf=np.linalg.norm(f[:,:,:2],axis=2)
        ratio=np.where(stance,sf/np.maximum(G,1.),0.)
        yslip=np.sum(a['slip'],axis=1)
        speed=dx/dur
        s=self.s
        summary=dict(model="G1_head_original" if s.p.head else "G1_no_head_original_torso_inertia",source=s.name,theta_deg=angle,mass_kg=mass,
           shell_solref_s=getattr(s,'soft',.006),
           duration_s=dur,dt_ms=dt*1000,control_ms=s.step*1000,initial_speed_mps=v[0,35],
           initial_qvel_max=abs(v[0]).max(),ball_x_m=dx,
           ball_y_mm=(q[-1,37]-q[0,37])*1000,ball_y_peak_mm=np.max(abs(q[:,37]-q[0,37]))*1000,
           pelvis_x_m=q[-1,0]-q[0,0],ball_speed_mps=speed,ball_gain_J=mass*9.81*dx*math.sin(math.radians(angle)),
           torso_lean_gravity_mean_deg=math.degrees(a['torso'].mean()),
           backwards_mm=np.max(np.maximum.accumulate(q[:,36])-q[:,36])*1e3,
           chest_mean_N=fn[:,0].mean(),chest_peak_N=fn[:,0].max(),chest_min_N=fn[:,0].min(),
           chest_time_above_10N=np.mean(fn[:,0]>10.),left_palm_N=fn[:,1].mean(),right_palm_N=fn[:,2].mean(),
           other_mean_N=fn[:,3].mean(),nonfoot_peak_N=a['nonfoot'].max(),self_peak_N=a['self_contact'].max(),
           ball_pen_max_mm=-a['penetration'].min()*1e3,
           ball_spin_ratio=R*np.sum(a['omega'][:,1])*dt/max(dx,1e-6),
           ball_bottom_mean_mmps=1e3*np.mean(np.linalg.norm(a['bottom'],axis=1)),
           foot_slip_weighted_mmps=1e3*np.sum(yslip)/np.sum(G),
           foot_z_L_mm=1e3*a['foot_z'][:,0].max(),foot_z_R_mm=1e3*a['foot_z'][:,1].max(),
           foot_pen_mm=-1e3*a['foot_z'].min(),
           stance_left_frac=stance[:,0].mean(),stance_right_frac=stance[:,1].mean(),
           support_0_frac=np.mean(samples==0),support_1_frac=np.mean(samples==1),
           mu_foot_peak=ratio.max(),mu_foot_99=np.quantile(ratio,.99),ground_peak_N=G.max(),
           min_joint_margin_rad=margin.min(),margin_joint=s.m.joint(worst_margin+1).name,
           max_joint_speed_radps=np.max(abs(v[:,6:35])),
           max_torque_ratio=np.max(abs(a['torque'])/self.limits),
           peak_target_step_rad=np.max(abs(np.diff(u,axis=0))),
           ext_force=False,ball_impulse_Ns={k:float(v) for k,v in self.impulse.items()})
        for i,key in enumerate(('L','R')):
            on=stance[:,i]
            dual=np.minimum(a['ends'][:,i,0],a['ends'][:,i,1])
            loaded=(G[:,i]>60.)
            tt=np.maximum(np.sum(loaded),1)
            summary[f'heel_toe_loaded_{key}']=np.sum(loaded&(dual>.08*G[:,i]))/tt
            summary[f'toe_only_{key}']=np.sum(loaded&(a['ends'][:,i,0]<1.))/tt
            summary[f'heel_only_{key}']=np.sum(loaded&(a['ends'][:,i,1]<1.))/tt
            if np.any(loaded):
                knee=np.degrees(q[:-1,10+6*i][loaded])
                summary[f'knee_{key}_deg_p5_mean_p95']=[float(x) for x in (np.percentile(knee,5),np.mean(knee),np.percentile(knee,95))]
                summary[f'cop_{key}_mm_p5_p95']=list(np.percentile(a['cop'][loaded,i,0]*1e3,[5,95]))
            changes=np.diff(np.r_[0,on,0].astype(int))
            st=np.where(changes==1)[0];ed=np.where(changes==-1)[0]
            bouts=[(x,y) for x,y in zip(st,ed) if (y-x)*dt>.1]
            slip=[]
            for x,y in bouts:
                slip.append(np.linalg.norm(a['sole'][x,i,:2]-a['sole'][y-1,i,:2]))
            summary[f'stances_{key}']=len(bouts)
            summary[f'foot_shift_{key}_mm']=max(slip,default=0.)*1e3
        on=fn[:,0]>10.
        if np.any(on):
            pts=a['torso_cp'][on]*1e3
            summary['torso_cp_local_min_mm']=pts.min(0).tolist()
            summary['torso_cp_local_max_mm']=pts.max(0).tolist()
        summary['active_region']='back' if s.p.direction<0 else 'chest'
        summary['vest']=s.p.vest
        summary['active_geom']='chest_pad' if s.p.vest else s.p.contact_geom
        summary['curved_palms']=s.p.pads
        if getattr(s,'padding_spec',None):summary['padding_spec']=s.padding_spec
        summary['impratio']=float(s.m.opt.impratio)
        if s.p.pads:
            for i,name in enumerate(('left','right')):
                num=np.sum(a['pad_load'][:,i]>.3,axis=1)
                summary[name+'_sites_over_0p3N_mean']=num.mean()
                summary[name+'_3_or_more_frac']=np.mean(num>=3)
        for k in [k for k in summary if k.startswith('chest_')]:
            summary['torso_'+k[6:]]=summary.pop(k)
        return {k:(v.item() if isinstance(v,np.generic) else v) for k,v in summary.items()}

    def save(self,name):
        a=self.arrays()
        report=self.report(a)
        report_text=json.dumps(report,indent=2,ensure_ascii=False)
        (DYNAMIC/(name+'.json')).write_text(report_text,encoding="utf-8")
        np.savez_compressed(DYNAMIC/(name+'.npz'),**a,report=report_text,plan=json.dumps(asdict(self.s.p)))
        return report

def replay(name,check=True):
    a=np.load(DYNAMIC/(name+'.npz'))
    plan=Plan(**json.loads(str(a['plan'])))
    info=json.loads(str(a['report']))
    pad=info.get('padding_spec') or {}
    pair=pad if 'friction_ref' in pad else None
    m,d,g=make(Case('chest' if plan.direction>0 else 'back',plan.angle,plan.mass,plan.head,plan.vest,plan.pads,plan.contact_geom=='back_guard'),True,float(info['dt_ms'])*1e-3,brace_pair=pair)
    if 'shell_solref_s' in info:
        m.geom_solref[m.geom('ball').id,0]=info['shell_solref_s']
        m.geom_solref[m.geom_contype & 2 != 0,0]=info['shell_solref_s']
    if 'impratio' in info:m.opt.impratio=info['impratio']
    if pad and pair is None:
        spec=info['padding_spec']
        gid=m.geom('chest_pad').id
        m.geom_priority[gid]=1
        m.geom_solref[gid,:]=spec['ref']
        m.geom_solimp[gid,:len(spec['imp'])]=spec['imp']
    qpos,qvel,ctrl=[a[k] for k in ('qpos','qvel','ctrl')]
    d.qpos[:]=qpos[0];d.qvel[:]=qvel[0]
    if check:
        eq,ev=0.,0.
        for k,u in enumerate(ctrl[:-1]):
            d.ctrl[:]=u
            mj.mj_step(m,d)
            eq=max(eq,np.max(abs(d.qpos-qpos[k+1])))
            ev=max(ev,np.max(abs(d.qvel-qvel[k+1])))
        print("replay max qpos/qvel abs err",eq,ev)
    return m,d,a

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--src',default='tv1')
    ap.add_argument('--name',default='testdrive')
    ap.add_argument('--time',type=float,default=4.)
    ap.add_argument('--speed',type=float,default=1.)
    ap.add_argument('--dt',type=float,default=.002)
    ap.add_argument('--affine',type=float,default=1.)
    ap.add_argument('--check',action='store_true')
    ap.add_argument('--replay',help='Validate an existing trajectory without saving any new samples')
    args=ap.parse_args()
    if args.replay:
        m,d,a=replay(args.replay)
        print('physics steps',len(a['t'])-1,'duration',round(float(a['t'][-1]),4))
        raise SystemExit(0)
    s=Cycle.load(args.src,dt=args.dt)
    rec=Trace(s)
    s.run(args.time,speed=args.speed,affine=args.affine,audit=rec)
    print(json.dumps(rec.save(args.name),indent=2))
    if args.check:replay(args.name)
