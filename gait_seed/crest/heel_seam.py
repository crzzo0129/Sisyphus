"""One-state contact sensitivity at the trailing seam of the uphill arc.

This experiment varies only the *buried* endpoint of the last chord.
It is a local constitutive response test, not an alternative successful run.
"""
import xml.etree.ElementTree as ET
import json,argparse
import numpy as np
from relay_verify import open_case,mj,OUT
from terrain import as_text

def shorten(s,xml,length):
    root=ET.fromstring(xml)
    geom=root.find(f".//geom[@name='grade_{s.g.chords:03d}']")
    pos=np.fromstring(geom.get('pos'),sep=' ')
    size=np.fromstring(geom.get('size'),sep=' ')
    T,N=s.tangents[s.pre-1],s.normals[s.pre-1]
    upper_edge=pos+size[0]*T+size[2]*N
    start=pos-size[0]*T+size[2]*N
    crossing=s.vertices[s.pre]
    assert abs((crossing-start)@N)<1.e-9
    buried=float((upper_edge-crossing)@T)
    assert 0.<=length<buried
    shift=.5*(buried-length)
    pos-=T*shift
    size[0]-=shift
    geom.set('pos',as_text(pos));geom.set('size',as_text(size))
    endpoint=pos+size[0]*T+size[2]*N
    assert abs((endpoint-crossing)@T-length)<1.e-10
    clearance=float((endpoint-crossing)@s.normals[s.pre])
    assert clearance<=1.e-10
    return ET.tostring(root,encoding='unicode'),dict(original_overhang_m=buried,
        retained_overhang_m=float(length),surface_below_straight_mm=-1000.*clearance)

def measure(m,d,s):
    f=[m.geom(n+'_foot').id for n in ('left','right')]
    floor={m.geom(n).id:n for n in s.faces}
    rows=[];names=['left','right'];values=np.zeros(2);cf=np.zeros(6)
    for j,c in enumerate(d.contact):
        a,b=c.geom1,c.geom2
        if a in f and b in floor:i=f.index(a);u=floor[b]
        elif b in f and a in floor:i=f.index(b);u=floor[a]
        else:continue
        mj.mj_contactForce(m,d,j,cf)
        if cf[0]<1.e-6:continue
        rows.append(dict(side=names[i],face=u,N=float(cf[0]),gap_mm=1000.*c.dist))
        values[i]+=cf[0]
    return dict(loaded_points=rows,foot_N=values.tolist(),total_N=float(values.sum()))

def evaluate(name,event,reference):
    m,s,sc,meta,x=open_case(name)
    ref=np.load(OUT/(name+'_audit.npz'))
    frame=round(event/sc.dt)
    assert abs(ref['t'][frame]-event)<1.e-7
    q,v,ctrl=x['qpos'],x['qvel'],x['ctrl']
    d=mj.MjData(m)
    d.qpos[:]=q[0];d.qvel[:]=v[0];d.ctrl[:]=q[0,7:36]
    mj.mj_forward(m,d)
    for j in range(frame):
        mj.mj_forward(m,d);d.ctrl[:]=ctrl[j];mj.mj_forward(m,d);mj.mj_step(m,d)
    assert np.array_equal(d.qpos,q[frame]) and np.array_equal(d.qvel,v[frame])
    mj.mj_forward(m,d);d.ctrl[:]=ctrl[frame]
    state=mj.mjtState.mjSTATE_INTEGRATION
    initial=np.zeros(mj.mj_stateSize(m,state))
    mj.mj_getState(m,d,initial,state);mj.mj_forward(m,d)
    base=measure(m,d,s)
    assert np.max(abs(np.array(base['foot_N'])-ref['ground_N'][frame,:2]))<1.e-5
    corners={}
    for side in ('left','right'):
        g=m.geom(side+'_foot').id
        R=d.geom_xmat[g].reshape(3,3)
        corners[side]=[float(s.project(d.geom_xpos[g]+R@np.array([a,b,-.008]))-s.lower.end)
            for a in (-.09,.09) for b in (-.03,.03)]
    xml=(OUT/(name+'_scene.xml')).read_text(encoding='utf8')
    cases=[]
    for length in (0.,.010,.020,.035,.050,.075,.125,.250,.500,1.):
        mod,details=shorten(s,xml,length)
        other=mj.MjModel.from_xml_string(mod)
        for attr in ('jnt_actfrcrange','body_inertia','body_mass','actuator_gainprm','pair_solref','pair_friction'):
            assert np.array_equal(getattr(m,attr),getattr(other,attr))
        assert m.opt.timestep==other.opt.timestep and np.array_equal(m.opt.gravity,other.opt.gravity)
        alt=mj.MjData(other)
        mj.mj_setState(other,alt,initial,state)
        mj.mj_forward(other,alt)
        assert np.array_equal(alt.qpos,d.qpos) and np.array_equal(alt.qvel,d.qvel) and np.array_equal(alt.ctrl,d.ctrl)
        row=measure(other,alt,s)
        row.update(details)
        cases.append(row)
    out=OUT/(reference+'.json')
    if out.exists():raise FileExistsError(out)
    result=dict(trace=name,qhash=meta['qhash'],frame=frame,time_s=float(event),base=base,
        corner_station_after_seam_m=corners,conditions=cases,notes=(
        'Single forward evaluation at the nominal state and command. Only the upper buried endpoint '
        'of grade_016 changes. Both legs, stroke, body dynamics, contacts, friction and gravity retain their '
        'original parameters. The exposed static envelope is unchanged. Full rollouts can diverge. '
        'Always report the nominal force separately.'))
    out.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(name,event,corners,base['total_N'],[(x['retained_overhang_m'],round(x['total_N'],3)) for x in cases])
    return result

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('name');a.add_argument('reference')
    a.add_argument('--time',type=float,default=25.854)
    b=a.parse_args();evaluate(b.name,b.time,b.reference)
