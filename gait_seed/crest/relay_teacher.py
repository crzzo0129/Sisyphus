"""Downsample verified trajectories without discarding physical control substeps."""
from relay_verify import open_case
from drive import clock
from summit import *
import argparse

def export(name,hz=50):
    m,s,sc,meta,trace=open_case(name)
    audit=json.loads((OUT/(name+'_audit.json')).read_text(encoding='utf8'))
    if not audit['passed'] or audit['qpos_sha256']!=meta['qhash']:
        raise ValueError('Only verified contact trajectories may be exported.')
    a=np.load(OUT/(name+'_audit.npz'))
    step=round(1./(hz*sc.dt))
    if step<1 or abs(hz*sc.dt*step-1.)>1.e-8:raise ValueError('Choose a divisor of the physics rate.')
    n=len(trace['t'])//step;end=n*step
    ix=np.arange(n)*step
    def sub(arr):return arr[:end].reshape((n,step)+arr.shape[1:])
    def mean(arr):return sub(arr).mean(axis=1)
    t=trace['t'][ix];g=meta['gait'][0]
    period=2.*g['step_t'];stop=period*g['stop_cycle'];brake=g['start']+stop
    u=np.array([clock(r-g['start'],g['ramp'])-clock(r-g['start']-stop,g['ramp']) for r in t])
    phase=(u/period)%1.;phase[abs(phase-1.)<1.e-10]=0.
    q,v=trace['qpos'][ix],trace['qvel'][ix]
    ql,vl=q.copy(),v.copy()
    origins=np.empty((n,3));rot=np.empty((n,3,3));angles=np.empty(n)
    stations=a['body_station'][ix];bs=a['ball_station'][ix]
    for i,station in enumerate(stations):
        origins[i],rot[i]=s.frame(station)
        angles[i]=s.angle(station)
        for j,k in ((0,0),(36,35)):
            ql[i,j:j+3]=rot[i].T@(q[i,j:j+3]-origins[i])
            mj.mju_mulQuat(ql[i,j+3:j+7],qy(angles[i]),q[i,j+3:j+7])
            vl[i,k:k+3]=rot[i].T@v[i,k:k+3]
    angular=angles*180./np.pi+sc.slope
    ba=a['grade_ball'][ix]
    states=['initial','approach','steepening','upper','round','sphere_on_deck','both_on_deck',
            'release','lower_arms','stand']
    code=np.zeros(n,dtype=np.int8)
    code[t>=g['start']]=1
    if not s.simple:
        code[bs>=s.g.start]=2;code[stations>=s.lower.end]=3
    code[bs>=s.begin]=4;code[bs>=s.end]=5
    code[t>=audit['first_both_feet_fully_on_deck_s']]=6
    code[t>=brake-meta['finish']['lead']]=7
    recovery=meta.get('recovery')
    if recovery:
        code[t>=brake+recovery['delay']]=8
        code[t>=brake+recovery['delay']+recovery['duration']+recovery['body_delay']]=9
    else:code[t>=brake+g['ramp']]=9
    rhs=origins+np.einsum('nij,nj->ni',rot,ql[:,36:39])
    error=float(abs(rhs-q[:,36:39]).max())
    if error>1.e-10:raise AssertionError('Local transform did not invert.')
    raw=dict(t=t,phase=phase,phase_sin_cos=np.column_stack((np.sin(2*np.pi*phase),np.cos(2*np.pi*phase))),
       stage_id=code,qpos=q,qvel=v,qpos_local=ql,qvel_local=vl,frame_origin=origins,frame_basis=rot,
       gravity_local=np.einsum('nji,j->ni',rot,m.opt.gravity),ctrl_first=trace['ctrl'][ix],
       ctrl_mean=mean(trace['ctrl']),ctrl_substeps=sub(trace['ctrl']),
       pressure_N=mean(trace['pad_N']),ground_N=mean(a['ground_N']),
       ground_min_N=sub(a['ground_N']).min(axis=1),
       F_world=mean(trace['F']),M_world=mean(trace['M']),
       F_local=np.einsum('nji,nkj->nki',rot,mean(trace['F'])),
       foot_reference_share=mean(trace['w_foot']),hand_reference_share=mean(trace['w_hand']),
       grade_under_pelvis_deg=angular,grade_under_ball_deg=ba,ball_station_m=bs,body_station_m=stations,
       progress=a['ball_center_path'][ix]-a['ball_center_path'][0],
       surface_under_sphere=np.stack([s.origin(value) for value in bs]),
       min_footprint_clearance_m=sub(a['footprint_gap']).min(axis=1),
       min_stronger_hand_N=sub(a['hand_N'].max(axis=1)).min(axis=1),
       torso_world_pitch_deg=a['torso_world_pitch'][ix],broad_palm_fraction=mean(a['broad'].astype(float)))
    load=mean(a['chest_N'])
    when_first=audit['first_chest_10N_s']
    when_last=audit['last_chest_10N_s']
    # 0 is no contact, 1 and 3 are hand phases, 2 is the chest exchange.
    mode=np.zeros(n,dtype=np.int8)
    if meta.get('palms_only',False):
        mode[t<=audit['last_hand_s']]=1
    else:
        mode[t<when_first]=1
        mode[(t>=when_first)&(t<=when_last)]=2
        mode[(t>when_last)&(t<=audit['last_hand_s'])]=3
    raw.update(transfer_id=mode,chest_normal_N=load,chest_normal_min_N=sub(a['chest_N']).min(axis=1),
        hand_chest_min_N=sub(a['chest_N']+a['hand_N'].sum(axis=1)).min(axis=1),
        chest_fraction=load/np.maximum(1.e-9,load+mean(a['hand_N']).sum(axis=1)),
        chest_normal_ref_N=mean(trace['chest_ref']),chest_share_ref=mean(trace['alpha']),
        chest_gap_m=trace['gap'][ix],chest_force_world=mean(trace['F_chest_world']),
        chest_moment_world=mean(trace['M_chest_world']),
        wrench_on_ball=mean(a['sphere_wrench']),tau=mean(a['actuator_torque']),
        action_correction_substeps=sub(trace['pad_delta'] if 'pad_delta' in trace else np.zeros_like(trace['ctrl'])))
    fields=dict(source=name,qhash=meta['qhash'],physics_hz=1./sc.dt,reference_hz=hz,stride=step,intervals=n,
        relay=meta['relay'],palms_only=meta.get('palms_only',False),transfer_labels=['after_release','early_hands','between_first_and_last_chest_over_10N','late_hands'],
        transfer_notes='Check actual loads within each interval. A mode label alone does not guarantee the contacts are loaded. Contact normals are scalar forces in N. Chest moment is about the torso body origin.',
        wrench='wrench_on_ball columns are left palm, right palm, floor, unplanned, chest. Within each column, linear force is world-frame and torque is body-frame. The force arrays without this designation are on the robot.',
        excluded_terminal_steps=len(trace['t'])-end,period_s=period,stage_labels=states,
        stage_notes='The deck event uses both complete finite foot boxes. Release means commanded detachment of both palms, not an artificial deletion of collision pairs.',
        units='m, s, N, N*m and rad unless a field ends in _deg',hill=meta['hill'],scene=meta['scene'],
        frame='Local instantaneous basis tangent to the ground at pelvis projection. Maps p_local to world as frame_origin + frame_basis @ p_local. Linear velocities are rotated. Root and ball angular velocities retain MuJoCo body coordinates.',
        state='qpos and qvel are first-substep values. Force, pressure and reference shares are means over the interval. The 500 Hz position-target controls are preserved in ctrl_substeps. Averages do not form a stabilizing 50 Hz policy.',
        qpos='Free pelvis xyz wxyz | 29 hinge joints | free boulder xyz wxyz',
        qvel='Free pelvis linear then angular | 29 hinge rates | free boulder linear then angular',
        ground='ground_N and ground_min_N are left foot, right foot, sphere. pressure_N is 2 by 9 forces per palm tile in N.',
        actuator_names=[m.actuator(j).name for j in range(m.nu)],joint_names=[m.joint(j+1).name for j in range(29)],
        kp=m.actuator_gainprm[:,0].tolist(),cmd_limits=m.actuator_ctrlrange.tolist(),
        initial_gravity=m.opt.gravity.tolist(),frame_roundtrip_max_error_m=error)
    base=OUT/(name+f'_reference_{hz}hz')
    np.savez_compressed(str(base)+'.npz',**raw,meta=json.dumps(fields))
    (OUT/(base.name+'.json')).write_text(json.dumps(fields,indent=2),encoding='utf8')
    print(name,n,step,error,np.bincount(code,minlength=10).tolist())
    return fields

if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('name');arg.add_argument('--hz',type=int,default=50)
    options=arg.parse_args();export(options.name,options.hz)
