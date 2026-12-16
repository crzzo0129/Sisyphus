"""Certify each static seed against an unfixed full-mesh MuJoCo scene.

A static solve is only accepted if it also holds under exact original servo
ranges, body weights, realistic finite contact solver parameters and a free
boulder. This is a hold test, not evidence of stepping.
"""
from model import *
from surface import mesh_query,mesh_source
import json,csv,itertools,hashlib
from collections import Counter

def read(p):
    return json.loads(p.read_text(encoding="utf-8"))

def find_files():
    return sorted(OUT.glob('*deg_*kg.json'))

def self_clearance(m,d,geoms):
    """Check nonadjacent self-contact across hands, arms, trunk, hips and legs.

    Exclude a link and up to two kinematic edges between it and its neighbors.
    The G1 shell meshes overlap in some adjacent articulated regions.
    """
    def ancestry(id):
        nodes=[]
        while id>0:
            nodes.append(id)
            id=m.body_parentid[id]
        return nodes
    chains={g:ancestry(m.body(b).id) for g,b in geoms.items()}
    gaps=[]
    for i,j in itertools.combinations(geoms,2):
        if i.endswith('_foot') or j.endswith('_foot'):continue
        a,b=chains[i],chains[j]
        n=next(a.index(k)+b.index(k) for k in a if k in b)
        if n<=2:continue
        if not any(k in s for k in ['wrist','elbow','palm','stem','knee','ankle','shoulder_yaw'] for s in (i,j)):
            continue
        gap=mj.mj_geomDistance(m,d,m.geom(i).id,m.geom(j).id,.15,None)
        gaps.append((float(gap),i,j))
    return sorted(gaps)

def audit(r,dt=.002,duration=2.,mcache=None):
    mode=r['mode']
    case=Case(mode,r['slope_deg'],r['mass_kg'],r['head'])
    cachekey=(case.head,case.slope,case.mass,dt)
    if mcache is None or cachekey not in mcache:
        m,_,g=make(case,True,dt)
        if mcache is not None:
            mcache[cachekey]=(m,g)
    else:
        m,g=mcache[cachekey]
    d=mj.MjData(m)
    d.qpos[:]=r['qpos']
    d.ctrl[:]=r['ctrl']
    q0=d.qpos.copy()
    mj.mj_forward(m,d)
    initial_self=self_clearance(m,d,g)[0]
    xn=mesh_query(m,d,r['active_geom'])
    other=[mesh_query(m,d,k)[0] for k,v in r['all_other_gaps_m'].items() if k in mesh_source() and v < .04]
    head=mesh_query(m,d,'head_link')[0] if case.head else None
    initial_arm_error=np.linalg.norm(xn[2]-r['active_contact_local_m'])
    qs=d.qpos[7:36]
    qr=m.jnt_range[1:30]
    qmargin=float(np.min(np.minimum(qs-qr[:,0],qr[:,1]-qs)))
    bp=m.geom('ball').id
    floor=m.geom('floor').id
    footids=np.array([m.geom(k+'_foot').id for k in ('left','right')])
    footprints=d.geom_xpos[footids].copy()
    max_drift=0.;max_pelvis=0.;max_ball_speed_final=0.;max_foot_drift=0.
    max_angular_final=0.;max_push=0.;max_torque_ratio=0.
    max_ground_nonfoot=0.; max_head=0.; impulse=Counter();min_gap=1.
    tail_contact=[];worst_headgap=head if case.head else None
    max_base_speed=0.;min_height=np.inf
    cf=np.empty(6)
    nsteps=round(duration/dt)
    named=[m.geom(i).name for i in range(m.ngeom)]
    torque_lim=m.jnt_actfrcrange[1:30,1]
    nonzero_external=False
    for j in range(nsteps):
        # d.contact is aligned with the pre-integration geometry of this substep.
        mj.mj_step(m,d)
        if np.any(d.qfrc_applied) or np.any(d.xfrc_applied):nonzero_external=True
        max_drift=max(max_drift,np.linalg.norm(d.qpos[36:39]-q0[36:39]))
        max_pelvis=max(max_pelvis,np.linalg.norm(d.qpos[:3]-q0[:3]))
        max_foot_drift=max(max_foot_drift,np.max(np.linalg.norm((d.geom_xpos[footids]-footprints)[:,:2],axis=1)))
        max_torque_ratio=max(max_torque_ratio,np.max(np.abs(d.qfrc_actuator[6:35])/torque_lim))
        min_height=min(min_height,d.qpos[2])
        if case.head and j%10==0:
            headgap=mj.mj_geomDistance(m,d,m.geom("head_link").id,bp,1,None)
            worst_headgap=min(worst_headgap,headgap)
        if j>=nsteps-round(.3/dt):
            max_base_speed=max(max_base_speed,np.linalg.norm(d.qvel[:3]))
            max_ball_speed_final=max(max_ball_speed_final,np.linalg.norm(d.qvel[35:38]))
            max_angular_final=max(max_angular_final,R*np.linalg.norm(d.qvel[38:41]))
        support=0.; active_support=0.
        for k,c in enumerate(d.contact):
            a,b=c.geom1,c.geom2
            if bp not in (a,b):
                if floor in (a,b) and a not in footids and b not in footids:
                    mj.mj_contactForce(m,d,k,cf)
                    max_ground_nonfoot=max(max_ground_nonfoot,cf[0])
                continue
            geom=b if a==bp else a
            if geom==floor:continue
            mj.mj_contactForce(m,d,k,cf)
            name=named[geom]
            if name=='head_link': max_head=max(max_head,cf[0])
            min_gap=min(min_gap,c.dist)
            support+=cf[0]
            impulse[name]+=dt*cf[0]
            if name==r["active_geom"]:active_support+=cf[0]
        max_push=max(max_push,support)
        if j>=nsteps-round(.3/dt):
            tail_contact.append(active_support)
        if d.qpos[2]<.42:break
    mj.mj_forward(m,d)
    last_self=self_clearance(m,d,g)[0]
    worst_self=min(initial_self,last_self)
    leftpush=sum(impulse.values())
    active_fraction=impulse[r['active_geom']]/max(1e-10,leftpush)
    status=[]
    def check(test,code):
        if not test:status.append(code)
    check(np.isfinite(d.qpos).all(),"nonfinite")
    check(abs(r['active_gap_m'])<.0006,"tangency")
    check(abs(r['active_y_error_m'])<.0003,"line")
    check(max(abs(v) for v in r['base_dynamics_residual'])<1e-6,"balance")
    check(r["max_tau_fraction"]<.98 and max_torque_ratio<.98,"joint_force")
    check(qmargin>=.005 and r["min_cmd_margin_rad"]>=.01,"servo")
    check(min(r["friction_margin_N"])>0.,"foot_mu")
    check(abs(r["cop_local_dx"])<=.078,"cop")
    check(abs(xn[0])<.001,"visible_gap")
    check(worst_self[0]>-.001,"self")
    check(min(r["all_other_gaps_m"].values())>=-.0005,"other_contact")
    check(min_height>.42,"fall")
    check(max_pelvis<.045,"pelvis")
    check(max_drift<.03 and max_ball_speed_final<.05 and max_angular_final<.08,"ball")
    check(max_foot_drift<.02,"foot_drift")
    check(active_fraction>.95 and tail_contact and min(tail_contact)>10.,"load")
    check(max_ground_nonfoot<2. and max_head<2.,"unwanted")
    check(not nonzero_external,"external")
    anatomically_valid=(mode=="shoulder" or xn[2][2]>.17)
    check(anatomically_valid,"low_contact")
    return dict(case=r["case"],dt_ms=dt*1000,pass_hold=not status,reasons="+".join(status),
                torso_forward_deg=r["torso_from_gravity_deg"],active=r["active_geom"],
                actual_gap_mm=xn[0]*1000,local_x_mm=xn[2][0]*1000,local_z_mm=xn[2][2]*1000,
                contact_position_error_mm=initial_arm_error*1000,head_min_mm=1000*worst_headgap if case.head else '',
                next_mesh_mm=1000*min(other) if other else ">40",
                self_mm=1000*worst_self[0],self_pair=worst_self[1]+" + "+worst_self[2],
                cop_margin_mm=1000*(.09-abs(r['cop_local_dx'])),friction_margin_N=min(r['friction_margin_N']),
                cmd_margin_rad=r["min_cmd_margin_rad"],max_tau_fraction=max_torque_ratio,
                max_foot_drift_mm=max_foot_drift*1000,ball_drift_mm=max_drift*1000,
                pelvis_drift_mm=max_pelvis*1000,tail_ball_speed_mps=max_ball_speed_final,
                tail_robot_speed_mps=max_base_speed,peak_normal_N=max_push,active_fraction=active_fraction,
                mean_normal_N=leftpush/duration,min_contact_gap_mm=min_gap*1000)

def savecsv(name,rows):
    with (OUT/name).open("w",encoding="utf-8",newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        for r in rows:
            w.writerow({k: round(float(v),6) if isinstance(v,(np.floating,float)) else v for k,v in r.items()})

if __name__=="__main__":
    import sys
    test2=len(sys.argv)>1 and sys.argv[1]=='--both'
    records=[]; accepted={};cache={}
    for p in find_files():
        r=read(p); ok=True
        for dt in ([.002,.001] if test2 else [.002]):
            a=audit(r,dt,mcache=cache)
            records.append(a)
            print(f"{p.stem} dt={a['dt_ms']} {'pass' if a['pass_hold'] else a['reasons']}  gap={a['actual_gap_mm']:.3f}mm"
                  f" self={a['self_mm']:.2f}mm ({a['self_pair']}) body/ball={a['pelvis_drift_mm']:.1f}/{a['ball_drift_mm']:.1f}mm"
                  f" F={a['mean_normal_N']:.1f}N",flush=True)
            ok=ok and a['pass_hold']
        if ok:
            keys=['mode','head','slope_deg','mass_kg','radius_m','note','qpos','ctrl','active_geom','active_contact_local_m',
                  'joint_torques_Nm','joint_names','torso_from_gravity_deg','ball_force_N']
            accepted[p.stem]={k:r[k] for k in keys}
    savecsv('certificates.csv',records)
    (OUT/'seed_library.json').write_text(json.dumps(accepted,indent=2))
    print('Accepted',len(accepted),'of',len(find_files()))
