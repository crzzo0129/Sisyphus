"""Separate material-limit tests for the horizontal deck.

The isolated test duplicates a measured release state without a robot.
The full experiment places a low rolling resistance on the horizontal
plateau in the XML before t=0 and keeps the robot actively controlled.
No contact coefficient is changed after initialization.
"""
from run_stop import recipe
from adaptive_stop import *
from verify import open_case

def material_xml(surface,scene,rho,probe=''):
    if rho<0.:raise ValueError('Nonnegative rolling parameter required.')
    tree=ET.fromstring(xml_for(surface,scene,probe=probe))
    selected=[g for g in tree.find('contact') if g.tag=='pair' and
              {g.get('geom1'),g.get('geom2')}=={'plateau','ball'}]
    if len(selected)!=1:raise ValueError('Need the original level plateau.')
    pair=selected[0];friction=[float(v) for v in pair.get('friction').split()]
    if len(friction)!=5 or pair.get('condim')!='6':raise ValueError('Expected the six-dimensional ground contact.')
    friction[3:]=[rho,rho]
    pair.set('friction',' '.join(str(v) for v in friction))
    if rho==0.:pair.set('condim','4')
    return ET.tostring(tree,encoding='unicode')

def isolate(source,name=None,values=(.015,.003,.001,.0),max_seconds=12.):
    name=name or source+'_limit'
    if (OUT/(name+'.json')).exists():raise FileExistsError(name)
    _,surface,scene,meta,x=open_case(source)
    report=json.loads((OUT/(source+'_outcome.json')).read_text(encoding='utf8'))
    verified=json.loads((OUT/(source+'_validated.json')).read_text(encoding='utf8'))
    if not verified['passed'] or report['qhash']!=meta['qhash']:raise ValueError('Need a verified release state.')
    dt=scene.dt;release=round(report['first_full_release_s']/dt)
    q=x['qpos'][release,36:43];v=x['qvel'][release,35:41]
    T=surface.tangent;g=9.81
    zone=Target();near=zone.station-zone.tolerance;far=zone.station+zone.tolerance
    v0=float(v[:3]@T)
    x0=float((q[:3]-surface.last)@T)
    if not (0.<x0<near and v0>0.):raise ValueError('Release unsuitable for this target.')
    I=scene.mass*scene.kappa*scene.R**2
    w,b,c,d=q[3:]
    axle=np.array([2.*(b*c+w*d),1.-2.*(b*b+d*d),2.*(c*d-w*b)])
    omega_y=float(v[3:]@axle)
    # Effective speed from total rolling momentum handles tiny slip at release.
    ve=(scene.mass*v0+I*omega_y/scene.R)/(scene.mass+I/scene.R**2)
    out=dict(release_source=source,qhash=meta['qhash'],station_m=x0,velocity_m_s=v0,
       effective_speed_m_s=ve,omega_y=omega_y,time_s=report['first_full_release_s'],
       zone_m=[near,far],room_m=far-x0,duration_upper_s=max_seconds,rows=[],
       interpretation='Ball-only continuation on the level deck. The ideal comparator assumes a rigid sphere rolling without slip, a level floor, no further hand contact, normal load mg, and a resisting moment capped by rho*mg. The simulation uses the original compliant contact model.')
    traces={}
    for rho in values:
        xml=material_xml(surface,scene,rho,'ball')
        m=mj.MjModel.from_xml_string(xml);data=mj.MjData(m)
        data.qpos[:]=q;data.qvel[:]=v
        mj.mj_forward(m,data)
        occupied=[];first_entry=None;last_exit=None
        for k in range(round(max_seconds/dt)+1):
            position=float((data.qpos[:3]-surface.last)@T)
            speed=float(data.qvel[:3]@T)
            row=(k*dt,position,speed,np.linalg.norm(data.qvel[:3]))
            occupied.append(row)
            if first_entry is None and position>=near:first_entry=row
            if last_exit is None and position>far:last_exit=row
            if position>surface.g.deck-.10:break
            if np.any(data.qfrc_applied) or np.any(data.xfrc_applied):raise ValueError('External force.')
            mj.mj_step(m,data)
        state=np.array(occupied);traces[f'rho_{round(rho*1.e6):05d}_um']=state
        tau=rho*scene.mass*g
        limit=rho*g/(scene.R*(1.+scene.kappa))
        dmin=ve*ve/(2.*limit) if limit>0. else None
        out['rows'].append(dict(rho_m=rho,condim=6 if rho>0 else 4,
             ideal_peak_resisting_moment_Nm=tau,ideal_max_decel_m_s2=limit,
             ideal_min_stop_m=dmin,ideal_stop_impossible_in_zone=bool(dmin is None or dmin>far-x0),
             enter_after_s=first_entry[0] if first_entry else None,
             exit_after_s=last_exit[0] if last_exit else None,exit_speed_m_s=last_exit[2] if last_exit else None,
             end_s=float(state[-1,0]),end_pos_m=float(state[-1,1]),end_speed_m_s=float(state[-1,2]),
             within_zone_and_still=bool(near<=state[-1,1]<=far and abs(state[-1,3])<.005)))
    (OUT/(name+'.json')).write_text(json.dumps(out,indent=2),encoding='utf8')
    np.savez_compressed(OUT/(name+'.npz'),columns=['elapsed_s','position_m','speed_m_s','speed_norm_m_s'],**traces)
    print(source,'release',x0,v0,'room',far-x0)
    for r in out['rows']:print(r['rho_m'],r['ideal_min_stop_m'],r['exit_speed_m_s'],r['end_pos_m'],r['end_speed_m_s'])
    return out

def full_material(name,rho=.001):
    if any((OUT/(name+s)).exists() for s in ('_material.json','_material.npz','_material.xml')):
        raise FileExistsError(name)
    p,f,r=preset('17b')
    target,cap=recipe()
    sim,initial,stop=new_controller(p,f,r,{},target,cap)
    xml=material_xml(sim.surface,sim.scene,rho)
    physical=mj.MjModel.from_xml_string(xml)
    if labels(physical,sim.surface)!=sim.labels:raise ValueError('Changed geometry.')
    old=sim.d;sim.m=physical;sim.d=mj.MjData(physical)
    sim.d.qpos[:]=old.qpos;sim.d.qvel[:]=old.qvel;sim.d.ctrl[:]=old.ctrl
    mj.mj_forward(sim.m,sim.d)
    trace=sim.run()
    x=trace;q=trace['qpos'];v=trace['qvel'];t=trace['t']
    T=sim.surface.tangent;X=(q[:,36:39]-sim.surface.last)@T;V=v[:,35:38]@T
    result=report(p,sim,trace);stats=score(name,sim,trace,result)
    def crossing(u):
        j=np.flatnonzero(X>=u)
        if not len(j):return None
        i=j[0]
        return dict(time_s=float(t[i]),station_m=float(X[i]),speed=float(V[i]),
                    robot_station_m=float((q[i,:3]-sim.surface.last)@T),base_y=float(q[i,1]))
    data=dict(name=name,plateau_rho_m=rho,other_terrain_rho_m=sim.scene.rolling,
              source_grade=asdict(sim.surface.g),nominal=initial,decision=stop.est.choice,statistics=stats,
              qhash=hashlib.sha256(q.tobytes()).hexdigest(),scene_sha256=hashlib.sha256(xml.encode()).hexdigest(),
              first_plateau=crossing(0.),entry=crossing(target.station-target.tolerance),
              exit=crossing(target.station+target.tolerance),last_station=float(X[-1]),
              last_speed=float(V[-1]),last_base_y=float(q[-1,1]),actual_end_s=float(t[-1]+sim.scene.dt),
              original_goal_s=sim.ref.end,material_note='Only ball-plateau rolling parameter is changed in the static world. No coefficient changes during the rollout. A failed controller outcome alone is not a proof of physical impossibility.')
    np.savez_compressed(OUT/(name+'_material.npz'),**trace,station_deck=X,speed_deck=V)
    (OUT/(name+'_material.xml')).write_text(xml,encoding='utf8')
    (OUT/(name+'_material.json')).write_text(json.dumps(data,indent=2),encoding='utf8')
    print(name,data)
    return data

def replay_material(name):
    x=np.load(OUT/(name+'_material.npz'))
    result=json.loads((OUT/(name+'_material.json')).read_text(encoding='utf8'))
    xml=(OUT/(name+'_material.xml')).read_text(encoding='utf8')
    m=mj.MjModel.from_xml_string(xml);d=mj.MjData(m)
    q=x['qpos'];v=x['qvel'];u=x['ctrl']
    if result['qhash']!=hashlib.sha256(q.tobytes()).hexdigest() or result['scene_sha256']!=hashlib.sha256(xml.encode()).hexdigest():
        raise ValueError('Scene or state mismatch.')
    d.qpos[:]=q[0];d.qvel[:]=v[0];d.ctrl[:]=q[0,7:36]
    mj.mj_forward(m,d);peak=0.
    for i in range(len(q)):
        peak=max(peak,float(abs(d.qpos-q[i]).max()),float(abs(d.qvel-v[i]).max()))
        if np.any(d.qfrc_applied) or np.any(d.xfrc_applied):raise ValueError('External forcing.')
        mj.mj_forward(m,d);d.ctrl[:]=u[i]
        mj.mj_forward(m,d);mj.mj_step(m,d)
    record=dict(name=name,frames=len(q),peak_state_error=peak,passed=peak<1.e-7)
    (OUT/(name+'_material_replay.json')).write_text(json.dumps(record,indent=2),encoding='utf8')
    print(record)
    return record

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag')
    p.add_argument('--source');p.add_argument('--rho',type=float,default=.001);p.add_argument('--replay',action='store_true')
    a=p.parse_args()
    if a.source:isolate(a.source,a.tag)
    elif a.replay:replay_material(a.tag)
    else:full_material(a.tag,a.rho)
