"""Independent 500-Hz forward replay, including the two palm/chest handovers.

No qpos is restored after initialization. Check actual geometry faces, sphere
rolling, measured loads, hand slip and elbow limits. A deck crossing requires
both finite foot boxes and the sphere to reach the genuinely horizontal part.
"""
from summit import *
import argparse,hashlib,time

def open_case(name):
    meta=json.loads((OUT/(name+'.json')).read_text(encoding='utf8'))
    x=np.load(OUT/(name+'.npz'));q=x['qpos']
    if hashlib.sha256(q.tobytes()).hexdigest()!=meta['qhash']:raise ValueError('Raw state hash mismatch.')
    s=Summit(Hill(**meta['hill']));sc=Scene(**meta['scene'])
    from relay_path import assembly, Relay, basis, compare_body
    cfg=Relay(**{k:v for k,v in meta['relay'].items() if k in vars(Relay())})
    _,script=basis(cfg)
    xml=assembly(s,sc,script,cfg.headless)
    path=OUT/(name+'_scene.xml')
    if path.exists() and path.read_text(encoding='utf8')!=xml:raise ValueError('Scene XML has changed.')
    m=mj.MjModel.from_xml_string(xml)
    compare_body(make(s,sc),m)
    assert m.geom('chest_pad').type==mj.mjtGeom.mjGEOM_CAPSULE
    assert np.allclose(m.geom('chest_pad').size,[.043,.045,0.],atol=1.e-10)
    if cfg.headless:assert mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,'shell_head_link')<0
    return m,s,sc,meta,x

def meta_row(v):
    return [float(y) for y in np.percentile(v,[0.,5.,50.,95.,100.])]

def replay(name):
    tick=time.time()
    m,s,sc,meta,x=open_case(name)
    q,v,ctrl,t=(x[k] for k in ('qpos','qvel','ctrl','t'))
    n=len(t);dt=sc.dt
    assert abs(m.opt.timestep-dt)<1.e-12
    assert (m.nq,m.nv,m.nu)==(43,41,29)
    assert all(m.jnt_type[j]==mj.mjtJoint.mjJNT_FREE for j in [0,m.njnt-1])
    assert np.array_equal(m.opt.gravity,meta['gravity'])
    assert np.max(abs(m.opt.gravity-sc.gravity))<1.e-7
    assert not m.neq
    ball=m.geom('ball').id;bid=m.geom_bodyid[ball]
    floor={m.geom(k).id:k for k in s.faces}
    fids=[m.geom(k+'_foot').id for k in ('left','right')]
    sites=[m.site(k+'_palm').id for k in ('left','right')]
    pads={m.geom(f'{side}_pad_{i}').id:(j,i) for j,side in enumerate(('left','right')) for i in range(9)}
    torso=m.body('torso_link').id;chest=m.geom('chest_pad').id
    assert all(np.allclose(m.geom_size[k],[.09,.03,.008],rtol=0.,atol=1.e-9) for k in fids)
    end=s.tangent
    normal=-m.opt.gravity/9.81
    assert abs(end@normal)<1.e-8
    stats=dict(source=name,frames=n,duration_s=n*dt,physics_hz=1./dt,controller_hz=1./dt,
               qpos_sha256=meta['qhash'],gravity=m.opt.gravity.tolist(),radius=sc.R,
               sphere_mass=float(m.body_mass[bid]),hill=asdict(s.g),
               analytic_radius_m=s.radius if s.g.top=='arc' else None,
               model_geometry=s.quality())
    target=np.empty((m.ngeom,3))
    for k,label in floor.items():
        if label=='straight':target[k]=s.normals[s.pre]
        elif label=='plateau':target[k]=s.normals[-1]
        elif label=='crown':target[k]=normal
        elif label=='summit':target[k]=[0.,0.,0.]
        else:target[k]=s.normals[s.faces.index(label)]
    d=mj.MjData(m)
    d.qpos[:]=q[0];d.qvel[:]=v[0];d.ctrl[:]=q[0,7:36]
    mj.mj_forward(m,d)
    ground=np.zeros((n,3));sliding=np.zeros_like(ground);depth=np.zeros_like(ground)
    footprint=np.zeros((n,2));angles=np.zeros((n,3));actual=np.zeros((n,3))
    count=np.zeros((n,3),int)
    wrist=np.zeros((n,2,3))
    load=np.zeros((n,2,9));point=np.zeros((n,2,9,2));hand_slip=np.zeros((n,2))
    extra=np.zeros(n);tau=np.zeros((n,29));wrench=np.zeros((n,5,6));trunk=np.zeros(n)
    chest_N=np.zeros(n);chest_slip=np.zeros(n);chest_depth=np.zeros(n)
    assert np.all(v[0]==0.)
    state_err=np.zeros((n,2));maxapplied=0.;maxdyn=0.
    visited={lab:np.zeros(3,dtype=int) for lab in s.faces}
    impulses={lab:np.zeros(3) for lab in s.faces}
    direction={lab:np.zeros(3) for lab in s.faces}
    count_bad=np.zeros(3,dtype=int);bad_force=np.zeros(3)
    contact_n=0;cf=np.zeros(6);jac=np.empty((3,m.nv))
    for i in range(n):
        state_err[i]=np.max(abs(d.qpos-q[i])),np.max(abs(d.qvel-v[i]))
        maxapplied=max(maxapplied,float(np.max(abs(d.qfrc_applied))),float(np.max(abs(d.xfrc_applied))))
        mj.mj_forward(m,d);d.ctrl[:]=ctrl[i]
        mj.mj_forward(m,d)
        tau[i]=d.qfrc_actuator[6:35]
        Rb=d.xmat[bid].reshape(3,3)
        X=d.xmat[torso].reshape(3,3)[:,2]
        trunk[i]=np.degrees(math.atan2(X@end,X@normal))
        for j,foot in enumerate(fids):
            center=d.geom_xpos[foot]
            Q=d.geom_xmat[foot].reshape(3,3)
            footprint[i,j]=(center-s.last)@end-np.abs(end@Q)@m.geom_size[foot]
            wrist[i,j]=d.site_xpos[sites[j]]
        for z,c in enumerate(d.contact):
            mj.mj_contactForce(m,d,z,cf)
            if cf[0]<1.e-8:continue
            a,b=c.geom1,c.geom2
            frame=c.frame.reshape(3,3)
            contact_n+=1
            if a==ball or b==ball:
                other=b if a==ball else a
                sign=-1. if a==ball else 1.
                force=sign*(cf[:3]@frame)
                moment=sign*(cf[3:]@frame)+np.cross(c.pos-d.qpos[36:39],force)
                j=2 if other in floor else pads[other][0] if other in pads else 4 if other==chest else 3
                wrench[i,j,:3]+=force;wrench[i,j,3:]+=moment@Rb
            if a in floor or b in floor:
                f=a if a in floor else b
                f_label=floor[f];other=b if a in floor else a
                if other==ball:j=2
                elif other in fids:j=fids.index(other)
                else:extra[i]+=cf[0];continue
                n_actual=frame[0] if a in floor else -frame[0]
                if f_label=='crown':
                    correct=c.pos-s.center;correct[1]=0.;correct/=np.linalg.norm(correct)
                elif f_label=='summit':
                    jx=np.clip(np.searchsorted(s.vertices[:,0],c.pos[0])-1,s.pre,len(s.normals)-1)
                    correct=s.normals[jx]
                else:
                    correct=target[f]
                err=math.degrees(math.acos(min(1.,max(-1.,n_actual@correct))))
                if err>2.:
                    count_bad[j]+=1;bad_force[j]=max(bad_force[j],cf[0])
                angles[i,j]=max(angles[i,j],err)
                actual[i,j]+=cf[0]*math.degrees(math.atan2(-(n_actual@end),n_actual@normal))
                visited[f_label][j]+=1
                direction[f_label][j]=max(direction[f_label][j],err)
                impulses[f_label][j]+=cf[0]*dt
                mj.mj_jac(m,d,jac,None,c.pos,m.geom_bodyid[other])
                sliding[i,j]+=cf[0]*np.linalg.norm(frame[1:]@(jac@d.qvel))
                ground[i,j]+=cf[0]
                count[i,j]+=1
                depth[i,j]=max(depth[i,j],-c.dist)
            elif a==ball and b==chest or b==ball and a==chest:
                assert c.dim==3 and m.geom_bodyid[chest]==torso
                chest_N[i]+=cf[0];chest_depth[i]=max(chest_depth[i],-c.dist)
                mj.mj_jac(m,d,jac,None,c.pos,torso)
                vel=jac@d.qvel
                mj.mj_jac(m,d,jac,None,c.pos,bid)
                chest_slip[i]+=cf[0]*np.linalg.norm(frame[1:]@(vel-jac@d.qvel))
            elif a==ball and b in pads or b==ball and a in pads:
                pad=a if a in pads else b
                j,k=pads[pad]
                load[i,j,k]+=cf[0]
                point[i,j,k]+=cf[0]*(d.site_xmat[sites[j]].reshape(3,3).T@(c.pos-wrist[i,j]))[1:]
                mj.mj_jac(m,d,jac,None,c.pos,m.geom_bodyid[pad])
                vel=jac@d.qvel
                mj.mj_jac(m,d,jac,None,c.pos,bid)
                hand_slip[i,j]+=cf[0]*np.linalg.norm(frame[1:]@(vel-jac@d.qvel))
            else:extra[i]+=cf[0]
        maxdyn=max(maxdyn,float(np.max(abs(wrench[i].sum(axis=0)-d.qfrc_constraint[35:41]))))
        mj.mj_step(m,d)
    if not np.array_equal(m.opt.gravity,meta['gravity']):raise ValueError('Gravity changed during simulation.')
    print(name,'physics replay finished',n,round(time.time()-tick,2),flush=True)
    actual/=np.maximum(1.e-8,ground)
    point/=np.maximum(1.e-8,load[:,:,:,None])
    hand=load.sum(axis=2)
    proportion=load/np.maximum(1.e-8,hand[:,:,None])
    point-=np.sum(point*proportion[:,:,:,None],axis=2)[:,:,None,:]
    cov=np.einsum('nki,nkij,nkil->nkjl',proportion,point,point)
    sigma=np.sqrt(np.maximum(0.,np.linalg.eigvalsh(cov)))
    broad=((proportion>=.10).sum(axis=2)>=3)&(sigma[:,:,0]>=.006)
    phase=x['station'];ball_s=np.array([s.project(p) for p in q[:,36:39]])
    pelvis_s=np.array([s.project(p) for p in q[:,:3]])
    shaft=np.array([s.angle(y) for y in ball_s])
    grade=sc.slope+np.degrees(shaft)
    path=ball_s-sc.R*shaft
    direction_t=np.stack((np.cos(shaft),np.zeros(n),np.sin(shaft)),axis=1)
    vel_t=np.sum(v[:,35:38]*direction_t,axis=1)
    geometric=s.gap(q[:,36:39],sc.R)
    rb=meta['gait'][0];start=rb['start']+rb['ramp'];stop=rb['start']+rb['stop_cycle']*2.*rb['step_t']
    walking=(t>=start)&(t<stop-1.e-9)
    incline=grade>=5.
    chest_loaded=chest_N>10.
    real=np.flatnonzero(chest_loaded)
    control=meta.get('palms_only',False)
    if control:
        # Equal-phase reference windows for a separately labelled hands-
        # only baseline. Never infer a real chest onset from this clock.
        cfg=meta['relay'];pr=2.*rb['step_t'];origin=rb['start']+.5*rb['ramp']
        first=origin+pr*(cfg['first']+cfg['close'])
        last_chest=origin+pr*cfg['back']
    else:
        if not len(real):raise ValueError('The chest never carried load.')
        first=t[real[0]];last_chest=t[real[-1]]
    chest_core=(t>=first+.60)&(t<=last_chest-.60)
    beginning=walking&(t<first-.6)&incline
    returning=(t>last_chest+.6)&incline
    net_contact=chest_N+hand.sum(axis=1)
    def swaps(mask):
        sample=hand[mask]
        ix=np.flatnonzero(abs(sample[:,0]-sample[:,1])>10.)
        arm=sample[ix].argmax(axis=1)
        return int((np.diff(arm)!=0).sum())
    masks={'whole':np.ones(n,bool),'walking':walking,'gravity_loaded':incline,
           'before_chest':beginning,'after_chest':returning,'chest_core':chest_core,
           'upper_straight':(phase>s.lower.end+.20)&(ball_s<s.begin-.20) if not s.simple else np.zeros(n,bool),
           'round':(ball_s>s.begin)&(ball_s<s.end),'plateau':ball_s>=s.end,
           'terminal':t>=t[-1]-1.+dt*.5}
    stats['windows']={}
    for label,sel in masks.items():
        if not sel.any():continue
        near=hand[sel].max(axis=1)
        stats['windows'][label]=dict(start=float(t[sel][0]),end=float(t[sel][-1]+dt),
            frames=int(sel.sum()),min_palm_N=float(near.min()),under10_hand_frames=int(np.sum(near<10.)),
            min_push_N=float(net_contact[sel].min()),under10_push_frames=int(np.sum(net_contact[sel]<10.)),
            min_chest_N=float(chest_N[sel].min()),max_chest_N=float(chest_N[sel].max()),
            mean_chest_N=float(chest_N[sel].mean()),chest_share=float(chest_N[sel].sum()/max(1.e-9,net_contact[sel].sum())),
            chest_slip_mm_s=float(1.e3*chest_slip[sel].sum()/max(1.e-9,chest_N[sel].sum())),
            measured_palm_lead_changes=swaps(sel),
            zero_hand_frames=int(np.sum(near<.1)),foot_min_N=float(ground[sel,:2].sum(axis=1).min()),
            ball_min_N=float(ground[sel,2].min()),foot_peak_N=float(ground[sel,:2].sum(axis=1).max()),
            footprint_min_to_deck_m=float(footprint[sel].min()),
            ball_tangent_mean_m_s=float(vel_t[sel].mean()),
            broad_palm_fraction=float(np.sum(broad[sel]*hand[sel])/max(1.e-9,hand[sel].sum())),
            physical_foot_slip_mm_s=float(1000.*sliding[sel,:2].sum()/max(1.e-9,ground[sel,:2].sum())),
            physical_ball_slip_mm_s=float(1000.*sliding[sel,2].sum()/max(1.e-9,ground[sel,2].sum())),
            physical_palm_slip_mm_s=float(1000.*hand_slip[sel].sum()/max(1.e-9,hand[sel].sum())),
            trunk_pitch_deg_p05_p50_p95=np.percentile(trunk[sel],[5.,50.,95.]).tolist())
    vnext=np.vstack((v[1:],d.qvel.copy()))
    work=np.einsum('nki,ni->nk',wrench,.5*(vnext[:,35:41]+v[:,35:41])).sum(axis=0)*dt
    U=-float(sc.mass*m.opt.gravity@(d.qpos[36:39]-q[0,36:39]))
    K=lambda v:.5*sc.mass*(np.sum(v[35:38]**2)+sc.kappa*sc.R**2*np.sum(v[38:41]**2))
    kin=float(K(d.qvel)-K(v[0]))
    bias=-.5*dt*sc.mass*m.opt.gravity@(d.qvel[35:38]-v[0,35:38])
    residual=float(U+kin-work.sum()-bias)
    last=masks['terminal'];sphere_speed=np.linalg.norm(v[last,35:38],axis=1)
    sphere_spin=np.linalg.norm(v[last,38:41],axis=1)
    base_speed=np.linalg.norm(v[last,:3],axis=1)
    feet=ground[:,:2].sum(axis=1)
    rating=m.jnt_actfrcrange[1:30]
    ratio=np.maximum(tau/rating[:,1],tau/rating[:,0])
    joint=np.minimum(q[:,7:36]-m.jnt_range[1:30,0],m.jnt_range[1:30,1]-q[:,7:36])
    bad_joint=np.unravel_index(joint.argmin(),joint.shape)
    alert=float(np.max(angles));swing=x['w_hand']<1.e-6
    stats.update(loaded_contact_samples=contact_n,
       replay_max_error_qpos_qvel=state_err.max(axis=0).tolist(),max_applied=maxapplied,
       force_reconstruction_error=maxdyn,unintended_N=float(extra.max()),
       gravity_consistent=bool(np.array_equal(m.opt.gravity,meta['gravity'])),
       min_ground_N=float(ground[:,2].min()),min_sole_pair_N=float(feet.min()),
       max_normal_error_deg=angles.max(axis=0).tolist(),normal_error_over_2deg=count_bad.tolist(),
       normal_error_peak_force_N=bad_force.tolist(),separation_max_mm=1.e3*float(geometric.max()),
       sphere_compression_max_mm=-1.e3*float(geometric.min()),
       maximum_torque_fraction=float(ratio.max()),saturation_frames=int(np.sum(np.any(ratio>=1.-1.e-8,axis=1))),
       min_knee_rad=float(q[:,[10,16]].min()),min_joint_rad=float(joint.min()),
       nearest_joint=m.joint(int(bad_joint[1]+1)).name,nearest_joint_time_s=float(t[bad_joint[0]]),
       grade_initial_deg=float(grade[0]),grade_high_deg=float(grade.max()),grade_terminal_deg=float(grade[-1]),
       progress_m=float(path[-1]-path[0]),height_gain_m=U/(9.81*sc.mass),
       max_roll_back_mm=1.e3*float(np.max(np.maximum.accumulate(path)-path)),
       max_lateral_mm=1.e3*float(np.max(abs(q[:,37]))),
       center_beyond_deck_m=float(ball_s[-1]-s.end),pelvis_beyond_deck_m=float(pelvis_s[-1]-s.end),
       first_ball_on_deck_s=float(t[ball_s>=s.end][0]) if np.any(ball_s>=s.end) else None,
       first_both_feet_fully_on_deck_s=float(t[(footprint>.0).all(axis=1)][0]) if np.any((footprint>.0).all(axis=1)) else None,
       last_hand_s=float(t[hand.sum(axis=1)>.1][-1]),end_window_s=1.,
       terminal_min_individual_foot_N=float(ground[last,:2].min()),
       terminal_max_sphere_speed_mm_s=float(sphere_speed.max()*1000.),
       terminal_max_angular_speed_rad_s=float(sphere_spin.max()),
       terminal_max_base_speed_mm_s=float(base_speed.max()*1000.),
       terminal_sphere_drift_mm=1.e3*float(np.linalg.norm(d.qpos[36:39]-q[last,36:39][0])),
       hand_load_array_mismatch=float(abs(load-x['pad_N']).max()),
       unplanned_swing_normal_fraction=float(np.sum(hand[walking]*swing[walking])/max(1.e-9,hand[walking].sum())),
       sphere_mechanical_work_J=dict(left=work[0],right=work[1],ground=work[2],other=work[3],chest=work[4]),
       first_chest_10N_s=None if control else float(first),last_chest_10N_s=None if control else float(last_chest),
       transfer_window_bounds_s=[float(first),float(last_chest)],palms_only=control,
       min_loaded_body_ball_N=float(net_contact[incline].min()),max_chest_indentation_mm=float(1000.*chest_depth.max()),
       max_chest_measured_N=float(chest_N.max()),duration_chest_10N_s=float(chest_loaded.sum()*dt),
       chest_load_array_mismatch=float(abs(chest_N-x['chest_N']).max()),
       maximum_tau_error=float(np.max(abs(tau-x['tau']))),
       potential_change_J=U,kinetic_change_J=kin,midpoint_correction_J=float(bias),energy_residual_J=residual,
       ground_contact={key:dict(count=v.tolist(),impulse_Ns=impulses[key].tolist(),
                              normal_error_max_deg=direction[key].tolist()) for key,v in visited.items()})
    required={'crown','plateau'} if s.g.top=='arc' else {'summit'} if s.g.top.endswith('mesh') else set()
    checks=dict(no_external_support=maxapplied==0.,actual_replay=np.max(state_err)<1.e-7,
         intended_duration=abs(n*dt-meta['results']['goal_s'])<dt,
         upper_plane_and_deck=grade.max()>s.g.high_deg-.01 and abs(grade[-1])<1.e-6 and
                              np.min(footprint[last])>.10 and ball_s[-1]>s.end+.72,
         crown_and_level_contact=all(np.all(impulses[k]>1.) for k in required),
         sphere_ground=ground[:,2].min()>10. and geometric.max()<1.e-6,
         sole_support=feet.min()>10. and ground[last,:2].min()>20.,
         correct_normals=alert<2.,only_planned_contacts=extra.max()<1.e-5,
         no_stationary_roll=sphere_speed.max()<.005 and sphere_spin.max()<.015,
         stance=base_speed.max()<.005,
         no_rollback=np.max(np.maximum.accumulate(path)-path)<.02 and np.max(abs(q[:,37]))<.10,
         joint_margin=joint.min()>0. and q[:,[10,16]].min()>.15,
         no_saturation=ratio.max()<1.-1.e-8,
         continuous_loading=np.all(net_contact[incline]>=10.),
         before_after_palm_handoffs=swaps(beginning)>=6 and swaps(returning)>=6,
         actual_chest_support=chest_core.sum()*dt>=2. and chest_N[chest_core].sum()>.5*net_contact[chest_core].sum()
              and np.max(chest_N[last])<1.e-6 and np.max(hand[last])<1.e-6,
         measured_forces=stats['hand_load_array_mismatch']<.0001 and stats['chest_load_array_mismatch']<.0001
              and stats['maximum_tau_error']<1.e-7,
         mechanical_audit=abs(residual)<1.e-5 and maxdyn<1.e-6 and abs(work[3])<1.e-8)
    if control:
        del checks['actual_chest_support']
        checks['palms_only_no_chest_contact']=chest_N.max()<1.e-6
    stats['checks']={k:bool(v) for k,v in checks.items()};stats['passed']=all(stats['checks'].values())
    stats['wall_s']=time.time()-tick
    (OUT/(name+'_audit.json')).write_text(json.dumps(stats,indent=2),encoding='utf8')
    np.savez_compressed(OUT/(name+'_audit.npz'),t=t,ground_N=ground,footprint_gap=footprint,
                         contact_count=count,normal_error_deg=angles,contact_grade_deg=actual,depth=depth,
                         sum_force_times_slip=sliding,hand_N=hand,hand_force_times_slip=hand_slip,
                         pad_sigma=sigma,broad=broad,wrist=wrist,actuator_torque=tau,sphere_wrench=wrench,
                         chest_N=chest_N,chest_slip_times_force=chest_slip,chest_depth=chest_depth,
                         torso_world_pitch=trunk,unplanned_N=extra,ball_station=ball_s,body_station=pelvis_s,
                         ball_center_path=path,sphere_gap=geometric,grade_ball=grade,speed_ball=vel_t)
    print(name,'passed',stats['passed'],'failed',[k for k,v in stats['checks'].items() if not v],
          'normal error',stats['max_normal_error_deg'],'terminal mm/s',stats['terminal_max_sphere_speed_mm_s'])
    return stats

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');a=p.parse_args();replay(a.name)
