"""Screen finite-end contacts. A passing screen must still undergo a full audit."""
import numpy as np
from relay_verify import open_case,mj,OUT
from relay_full import get
from pathlib import Path
import json,argparse,math

def screen(name):
    m,s,sc,meta,data=open_case(name)
    d=mj.MjData(m)
    q,v,t,u=(data[k] for k in ('qpos','qvel','t','ctrl'))
    if s.g.top!='arc':raise ValueError('This diagnostic applies to a cylindrical summit.')
    feet=[m.geom(k+'_foot').id for k in ('left','right')]
    body=[m.geom(k).id for k in ['straight','plateau']]
    normals=[s.normals[s.pre],s.normals[-1]];tangents=[s.tangents[s.pre],s.tangent]
    start=s.origin(s.begin)
    origins=[start,s.last]
    findings=[];cf=np.zeros(6)
    # Only samples where the robot stands near a finite foot-ground seam.
    roi=np.where((np.abs(q[:,0]-start[0])<.95)|(np.abs(q[:,0]-s.last[0])<.95))[0]
    for i in roi:
        d.qpos[:]=q[i]
        mj.mj_fwdPosition(m,d)
        for j,c in enumerate(d.contact):
            if c.geom1 in body and c.geom2 in feet:k=body.index(c.geom1);foot=c.geom2;sign=1.
            elif c.geom2 in body and c.geom1 in feet:k=body.index(c.geom2);foot=c.geom1;sign=-1.
            else:continue
            cosa=sign*(c.frame[:3]@normals[k])
            if cosa>math.cos(math.radians(2.)):continue
            point=c.pos.copy()
            rel=d.geom_xmat[foot].reshape(3,3).T@(point-d.geom_xpos[foot])
            findings.append(dict(index=int(i),time_s=float(t[i]),surface=m.geom(body[k]).name,
                foot=m.geom(foot).name,angle_deg=float(math.degrees(math.acos(np.clip(cosa,-1.,1.)))),
                offset_um=float(1.e6*(point-origins[k])@tangents[k]),foot_xyz_mm=(1000.*rel).tolist(),
                depth_um=-1.e6*float(c.dist)))
    print(name,'potential seam contacts',len(findings),[r['time_s'] for r in findings[:3]],flush=True)
    return m,s,sc,meta,data,findings

def diagnose(name,tag):
    m,s,sc,meta,x,findings=screen(name)
    out=OUT/(tag+'.json')
    if out.exists():raise FileExistsError(out)
    audit=get(name,'_audit');a=np.load(OUT/(name+'_audit.npz'))
    assert audit['qpos_sha256']==meta['qhash']
    q,v,t,u=(x[k] for k in ('qpos','qvel','t','ctrl'))
    d=mj.MjData(m);cf=np.zeros(6)
    by_index={}
    for pt in findings:by_index.setdefault(pt['index'],[]).append(pt)
    if by_index:
        d.qpos[:]=q[0];d.qvel[:]=v[0];d.ctrl[:]=q[0,7:36];mj.mj_forward(m,d)
        for i in range(max(by_index)+1):
            assert np.array_equal(d.qpos,q[i]) and np.array_equal(d.qvel,v[i])
            mj.mj_forward(m,d);d.ctrl[:]=u[i];mj.mj_forward(m,d)
            if i in by_index:
                k=0
                for j,c in enumerate(d.contact):
                    front=m.geom(c.geom1).name;back=m.geom(c.geom2).name
                    if front in ('straight','plateau') and back in ('left_foot','right_foot'):
                        surface=front;foot=back;sign=1.
                    elif back in ('straight','plateau') and front in ('left_foot','right_foot'):
                        surface=back;foot=front;sign=-1.
                    else:continue
                    normal=s.normals[s.pre] if surface=='straight' else s.normals[-1]
                    if sign*c.frame[:3]@normal>math.cos(math.radians(2.)):continue
                    row=by_index[i][k];k+=1
                    assert row['surface']==surface and row['foot']==foot
                    mj.mj_contactForce(m,d,j,cf)
                    row['normal_N']=float(cf[0])
                    row['force_world_on_foot_N']=(sign*(cf[:3]@c.frame.reshape(3,3))).tolist()
                assert k==len(by_index[i])
            mj.mj_step(m,d)
    contacts=[r for r in findings if r['normal_N']>=1.e-8]
    right=[r for r in contacts if r['foot']=='right_foot']
    assert len(right)==audit['normal_error_over_2deg'][1]
    assert abs(max((r['normal_N'] for r in right),default=0.)-audit['normal_error_peak_force_N'][1])<1.e-6
    result=dict(source=name,qhash=meta['qhash'],count_loaded=len(contacts),frames=len({p['index'] for p in contacts}),
                peak_N=max((r['normal_N'] for r in contacts),default=0.),
                region_note='Evaluated finite straight and plateau end contacts within 0.95 m of the base-x crossing.',
                contacts=contacts)
    out.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(name,'loaded anomalous normals',len(contacts),result['peak_N'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('--report')
    a=p.parse_args()
    if a.report:diagnose(a.name,a.report)
    else:screen(a.name)
