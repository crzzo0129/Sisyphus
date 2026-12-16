"""Independent playback and load-transfer audit for an uninterrupted run.

Load a saved fixed-scene XML and integrate the initial state using only a
sequence of native joint-position controls. Geometry, gravity, mass and
contacts remain fixed. A force on the sphere contributes to uphill motion
through translation and the moment driving forward rolling.
"""
from walk_pad import *
from certify import handoffs
from bridge_stats import folder
import hashlib

def longest_interval(t,mask):
    changes=np.diff(np.r_[False,mask,False].astype(int))
    i=np.flatnonzero(changes==1)
    j=np.flatnonzero(changes==-1)
    if i.size==0:return dict(begin=None,end=None,duration=0.)
    k=(j-i).argmax()
    return dict(begin=float(t[i[k]]),end=float(t[j[k]-1]+t[1]),duration=float((j[k]-i[k])*t[1]))
def value(x):return float(x)
def weighted(x,w):
    return float((x*w).sum()/max(1e-18,w.sum()))
def foot_touches(force,x,t):
    # Contact impulses can recross a threshold. Require a sustained unloaded
    # swing, at least 30 mm advancement, then sustained load on a later step.
    off=0;on=0;prev=x[0];count=0;pending=False
    for j,u in enumerate(force):
        if u<10.:
            off+=1;on=0
            if off*(t[1]-t[0])>=.055:pending=True
        elif u>25.:
            on+=1;off=0
            if pending and on*(t[1]-t[0])>=.035 and x[j]-prev>=.03:
                count+=1;prev=x[j];pending=False
        else:off=0;on=0
    return count

def summarize_stages(A,p,w,FG,slip,depth,tilt,footstep,mg,sc,g,anchor=None):
    t=A['t'];q=A['qpos'];v=A['qvel'];n=A['N'];dt=t[1]
    hands=n[:,:2].sum(axis=1);chest=n[:,2];tot=hands+chest
    hit=np.flatnonzero(chest>2.)
    touch=t[hit[0]] if len(hit) else anchor
    if touch is None:raise ValueError('No chest contact. Supply a paired reference window with --paired.')
    settle=t[-1]+dt-1.
    stop=g.start+g.ramp*.5+2*g.step_t*g.stop_cycle
    takeover=longest_interval(t,(chest>hands)&(chest>25.))
    both=(hands>=10)&(chest>=10)
    stages={'all':np.ones(len(t),dtype=bool),
        'hand_cruise':(t>=g.start+g.ramp)&(t<touch-.5),
        'handover':(t>=touch-.3)&(t<touch+.55),
        'chest_cruise':(t>=touch+.55)&(t<stop-.25),
        'halt':t>=settle}
    stages={key:z for key,z in stages.items() if z.any()}
    # Actual forces and rolling moments on the sphere. Fx + My/R is the
    # virtual-work-equivalent force for a no-slip forward rolling increment.
    feff=FG[:,:,0]+FG[:,:,4]/sc.R
    share=feff[:,:3].sum(axis=1)
    def one(s):
        j=np.flatnonzero(s);a=j[0];b=j[-1]
        return dict(begin_s=value(t[a]),end_s=value(t[b]+dt),
            displacement_m=value(q[b,36]-q[a,36]),speed_mean_mps=value(v[s,35].mean()),
            lean_world_deg=value(np.mean(tilt[s])),
            arm_peak_Nm=value(np.max(abs(A['tau'][s,15:]))),
            arm_norm_Nm=value(np.linalg.norm(A['tau'][s,15:],axis=1).mean()),
            arm_abs_power_W=value(np.sum(abs(A['tau'][s,15:]*v[s,21:35]),axis=1).mean()),
            leg_abs_power_W=value(np.sum(abs(A['tau'][s,:12]*v[s,6:18]),axis=1).mean()),
            total_abs_power_W=value(np.sum(abs(A['tau'][s]*v[s,6:35]),axis=1).mean()),
            normal_load_chest_pct=100*value(chest[s].sum()/max(1e-8,tot[s].sum())),
            effective_push_chest_pct=100*value(feff[s,2].sum()/max(1e-8,share[s].sum())),
            uphill_push_N=FG[s,:3,0].mean(axis=0).tolist(),
            rolling_moment_Nm=FG[s,:3,4].mean(axis=0).tolist(),
            net_push_N=feff[s,:3].mean(axis=0).tolist(),
            force_mean_N=n[s,:6].mean(axis=0).tolist(),force_max_N=n[s,:6].max(axis=0).tolist(),
            chest_std_N=value(chest[s].std()),chest_min_N=value(chest[s].min()),
            chest_active_pct=100*value(np.mean(chest[s]>10)),
            hand_active_pct=100*value(np.mean(hands[s]>10)),
            support_min_N=value(tot[s].min()),support_peak_N=value(tot[s].max()),
            support_below10_ms=value((tot[s]<10.).sum()*1000*dt),
            sole_min_N=value(n[s,3:5].sum(axis=1).min()),
            ground_min_N=value(n[s,5].min()),
            slip_foot_mps=value(slip[s,3:5].sum()/max(1e-8,n[s,3:5].sum())),
            slip_palm_mps=value(slip[s,:2].sum()/max(1e-8,hands[s].sum())),
            slip_chest_mps=value(slip[s,2].sum()/max(1e-8,chest[s].sum())),
            slip_floor_mps=value(slip[s,5].sum()/max(1e-8,n[s,5].sum())),
            deepest_mm=(depth[s].max(0)*1e3).tolist(),
            wide_hand_impulse_pct=100*weighted(w[s],n[s,:2]),
            foot_progress_m=(footstep[b,:,0]-footstep[a,:,0]).tolist())
    results={label:one(s) for label,s in stages.items()}
    first=np.searchsorted(t,touch)
    displ=q[:,36]-q[0,36]
    pos=displ[first]
    return dict(touch_s=value(touch),pretravel_m=value(pos),after_m=value(displ[-1]-pos),
        total_m=value(displ[-1]),max_rollback_mm=value(1e3*(np.maximum.accumulate(displ)-displ).max()),
        max_y_mm=value(1e3*abs(q[:,37]).max()),end_speed_mps=value(abs(v[t>=settle,35]).max()),
        both_overlap_ms=value(1000*dt*np.sum(both)),first_overlap=longest_interval(t,both&(t<touch+.55)),
        main_chest_interval=takeover,unassisted_chest_interval=longest_interval(t,(chest>25.)&(hands<1.)),
        handoffs_s=handoffs(dict(t=t,pad_N=p),dt,t<touch),
        steps_after_contact=[foot_touches(n[first:,3+i],footstep[first:,i,0],t[first:]) for i in range(2)],
        stages=results)
def check_motion(name,save=True,anchor=None):
    # Use the exact XML and arrays delivered to the viewer.
    root=folder/name
    config=json.loads(root.with_suffix('.json').read_text(encoding='utf8'))
    if config.get('short') or config.get('fast'):raise ValueError('Need a full, uncached run')
    sc=Scene(**config['scene'])
    if 'grade' in config:
        g=Walk(stop_cycle=config['plan']['cycles'],start=.5,ramp=.56,step_t=.38)
    else:g=Walk(**config['gait'])
    m=mj.MjModel.from_xml_path(str(root.with_suffix('.xml')))
    A=dict(np.load(root.with_suffix('.npz')))
    t=A['t'];q=A['qpos'];v=A['qvel'];u=A['ctrl'];n=len(t)
    dt=m.opt.timestep
    assert t[0]==0. and abs(t[-1]-(n-1)*dt)<1e-9 and not np.any(v[0])
    d=mj.MjData(m)
    d.qpos[:]=q[0];d.qvel[:]=v[0];d.ctrl[:]=q[0,7:36]
    mj.mj_forward(m,d)
    labels=[m.geom(i).name for i in range(m.ngeom)]
    floor={i for i,s in enumerate(labels) if s=='floor' or s.startswith('grade_')}
    foot={m.geom(side+'_foot').id:i for i,side in enumerate(SIDES)}
    ball=m.geom('ball').id;stone=m.geom_bodyid[ball]
    palm={m.geom(side+'_pad_'+str(j)).id:(i,j) for i,side in enumerate(SIDES) for j in range(9)}
    chest=m.geom('chest_pad').id
    ids=[m.site(s+'_palm').id for s in SIDES]
    soles=[m.site(s+'_sole').id for s in SIDES]
    torso=m.body('torso_link').id
    P=np.zeros((n,2,9));pos=np.zeros((n,2,9,2))
    raw=np.zeros((n,7))
    slip=np.zeros((n,6));depth=np.zeros_like(slip)
    footstep=np.zeros((n,2,3))
    FG=np.zeros((n,4,6));tilt=np.zeros(n);spin=np.zeros((n,3));grade=np.zeros((n,3))
    shear=np.zeros((n,4))
    jv=np.zeros((3,m.nv));cf=np.zeros(6)
    dev=np.zeros((n,4))
    minctrl=float(np.minimum(u-m.actuator_ctrlrange[:,0],m.actuator_ctrlrange[:,1]-u).min())
    minq=float(np.minimum(q[:,7:36]-m.jnt_range[1:30,0],m.jnt_range[1:30,1]-q[:,7:36]).min())
    tau=A['tau']
    mintau=float(np.minimum(tau-m.jnt_actfrcrange[1:30,0],m.jnt_actfrcrange[1:30,1]-tau).min())
    visited=[set(),set(),set()]
    for i in range(n):
        dev[i,0]=abs(d.qpos-q[i]).max()
        dev[i,1]=abs(d.qvel-v[i]).max()
        mj.mj_forward(m,d)
        d.ctrl[:]=u[i]
        dev[i,3]=max(abs(d.qfrc_applied).max(),abs(d.xfrc_applied).max())
        R=d.xmat[torso].reshape(3,3)
        tilt[i]=np.rad2deg(math.atan2(R[0,2],R[2,2]))-sc.slope
        spin[i]=d.xmat[stone].reshape(3,3)@v[i,38:41]
        footstep[i]=d.site_xpos[soles]
        mj.mj_step(m,d)
        dev[i,2]=abs(d.qfrc_actuator[6:35]-tau[i]).max()
        for k,c in enumerate(d.contact):
            mj.mj_contactForce(m,d,k,cf)
            if cf[0]<1e-6:continue
            a,b=int(c.geom1),int(c.geom2);target=6
            if ball in (a,b):
                gid=b if a==ball else a
                if gid in floor:target=5
                elif gid in palm:
                    h,j=palm[gid];target=h
                    P[i,h,j]+=cf[0]
                    pos[i,h,j]=(c.pos-d.site_xpos[ids[h]])@d.site_xmat[ids[h]].reshape(3,3)[:,1:]
                elif gid==chest:target=2
                sign=1. if b==ball else -1.
                axis=c.frame.reshape(3,3)
                f=sign*cf[:3]@axis
                torque=sign*cf[3:6]@axis
                x,y,z=c.pos-q[i,36:39]
                torque+=np.array([y*f[2]-z*f[1],z*f[0]-x*f[2],x*f[1]-y*f[0]])
                slot=3 if target==5 else target
                if slot<4:
                    FG[i,slot,:3]+=f
                    FG[i,slot,3:]+=torque
                    shear[i,slot]+=math.hypot(cf[1],cf[2])
            elif a in floor or b in floor:
                gid=b if a in floor else a
                if gid in foot:target=3+foot[gid]
            raw[i,target]+=cf[0]
            if target==6:continue
            depth[i,target]=max(depth[i,target],-c.dist)
            if a in floor or b in floor:
                normal=c.frame[:3]
                # The tangent pointing uphill is invariant to normal sign.
                beta=math.atan2(-normal[0]*np.sign(normal[2]),abs(normal[2]))
                grade[i,target-3]+=beta*cf[0]
                visited[target-3].add(labels[a if a in floor else b])
            vel=np.zeros(3)
            for body,sign in [(m.geom_bodyid[a],1.),(m.geom_bodyid[b],-1.)]:
                if body==0:continue
                mj.mj_jac(m,d,jv,None,c.pos,body)
                vel+=sign*(jv@v[i])
            slip[i,target]+=cf[0]*np.linalg.norm(c.frame.reshape(3,3)[1:]@vel)
    grade/=np.maximum(raw[:,3:6],1e-12)
    dN=float(abs(A['N']-raw).max())
    assert np.allclose(raw[:,:2],P.sum(axis=2))
    frac=P/np.maximum(1e-12,P.sum(axis=-1,keepdims=True))
    dloc=pos-np.sum(frac[:,:,:,None]*pos,axis=2,keepdims=True)
    C=(frac[:,:,:,None]*dloc).swapaxes(-1,-2)@dloc
    sigma=1000*np.sqrt(np.maximum(0.,np.linalg.eigvalsh(C)))
    from tile_quality import combine,zones
    pooled,points,_=combine(P,pos)
    share=zones(pooled,points)/np.maximum(raw[:,:2,None],1e-12)
    broad=((share>=.1).sum(axis=-1)>=3)&(sigma[:,:,0]>=8)&(sigma[:,:,1]>=10)
    world_impulse=dt*FG[:-1].sum(axis=(0,1))
    grav=m.opt.gravity
    impulse=sc.mass*(v[-1,35:38]-v[0,35:38]-grav*t[-1])
    spin_impulse=sc.kappa*sc.mass*sc.R**2*(spin[-1]-spin[0])
    resid=np.r_[impulse,spin_impulse]-world_impulse
    local=FG.copy()
    beta=grade[:,2,None]
    local[:,:,0]=np.cos(beta)*FG[:,:,0]+np.sin(beta)*FG[:,:,2]
    local[:,:,2]=np.cos(beta)*FG[:,:,2]-np.sin(beta)*FG[:,:,0]
    A['N']=raw
    result=summarize_stages(A,P,broad,local,slip,depth,tilt,footstep,grade,sc,g,anchor)
    if not np.any(raw[:,2]>2.):
        result['paired_anchor_s']=anchor
        for key in ('touch_s','pretravel_m','after_m','steps_after_contact'):result[key]=None
        result['stages']['paired_cruise']=result['stages'].pop('chest_cruise')
        result['stages']['paired_transition']=result['stages'].pop('handover')
    if 'grade' in config:
        trigger=config['summary'].get('trigger',{})
        i=int(np.searchsorted(t,trigger.get('trigger_s',0.)-.0001))
        result['trigger']=trigger
        result['observed_sole_deg']=float(np.average(np.rad2deg(grade[max(0,i-380):i,:2])+sc.slope,
                weights=raw[max(0,i-380):i,3:5])) if i>380 else None
        instant=local[:,:3,0]+local[:,:3,4]/sc.R
        result['observed_push_N']=float(instant[i-380:i].sum(axis=1).mean()) if i>380 else None
        result['grade_sphere_deg']=[float(sc.slope),float(sc.slope+np.rad2deg(grade[-1,2]))]
        result['visited']=[sorted(group) for group in visited]
        result['n_ground_planes']=len(floor)
    peak=dev.max(axis=0)
    result.update(height_m=float(-grav@(q[-1,36:39]-q[0,36:39])/9.81),
        replay_peak=dict(zip(('qpos','qvel','torque','external'),map(float,peak))),peak_N_error=dN,
        linear_balance_Ns=resid[:3].tolist(),angular_balance_Nms=resid[3:].tolist(),
        min_joint_margin_rad=minq,min_cmd_margin=minctrl,min_torque_margin_Nm=mintau,
        other_peak_N=value(raw[:,6].max()),qhash=hashlib.sha256(q.tobytes()).hexdigest(),
        chest_shear_ratio=value(shear[:,2].sum()/max(1.e-10,raw[:,2].sum())),
        terminal_y_speed_mps=value(abs(v[t>t[-1]-.5,36]).max()))
    result['checks']=dict(native_controls_only=bool(peak.max()<1e-7 and dN<1e-6),
        no_extra=bool(raw[:,6].max()<=1e-6),impulse=bool(abs(resid).max()<2e-5),
        no_gaps=bool(result['stages']['all']['support_min_N']>10. and min(result['stages']['all']['sole_min_N'],result['stages']['all']['ground_min_N'])>0.),
        within_limits=bool(min(minq,minctrl,mintau)>-1e-7))
    print(name,result['checks'],'resid',resid.round(9),'mean chest effective %',result['stages'].get('chest_cruise',{}).get('effective_push_chest_pct'))
    if save:
        (folder/(name+'_check.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
        np.savez_compressed(folder/(name+'_check.npz'),N=raw,pad=P,pad_pos=pos,sigma=sigma,broad=broad,world=FG,local=local,
            slip=slip,depth=depth,tilt=tilt,grade=grade,footstep=footstep,shear=shear)
    return result
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('names',nargs='+')
    ap.add_argument('--paired',help='For a hands-only control use the paired transfer name')
    args=ap.parse_args()
    anchor=None
    if args.paired:
        anchor=json.loads((folder/(args.paired+'.json')).read_text(encoding='utf8'))['summary']['touch']
    for name in args.names:check_motion(name,anchor=anchor)
