"""Increasing-grade course in one inertial frame. Gravity is never modified."""
from pathlib import Path
from copy import deepcopy
import sys
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from .model import scene_xml,dims

try:
    from gait_seed.terrain import Grade,Surface,qy,ry,as_text,floor_names
except ModuleNotFoundError as exc:
    if exc.name!='scene':raise
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gait_seed'))
    from gait_seed.terrain import Grade,Surface,qy,ry,as_text,floor_names

def make(cfg,grade):
    g=grade if isinstance(grade,Grade) else Grade(**grade)
    if g.kind!='planes' or g.final_deg<=g.initial_deg or abs(g.initial_deg-cfg.slope)>1.e-8:
        raise ValueError(g)
    surface=Surface(g)
    root=ET.fromstring(scene_xml(cfg))
    world=root.find('worldbody')
    floor=world.find("./geom[@name='floor']")
    world.remove(floor)
    contact=root.find('contact')
    pairs=[p for p in contact if 'floor' in (p.get('geom1'),p.get('geom2'))]
    for p in pairs:contact.remove(p)
    # Every previous ground collision pair remains enabled on *all* faces.
    # Planes bound the obstacle below the upper envelope. No vertical edges.
    for i,label in enumerate(floor_names(surface)):
        geo=deepcopy(floor)
        mid=.5*(surface.vertices[i+1]+surface.vertices[i])
        geo.attrib.update(name=label,type='plane',pos=as_text(mid),quat=as_text(qy(-surface.angles[i])),
                          size=as_text([surface.lengths[i]*.5,g.width*.5,.1]))
        world.append(geo)
        for ref in pairs:
            p=deepcopy(ref)
            p.set('geom1' if p.get('geom1')=='floor' else 'geom2',label)
            contact.append(p)
    m=dims(mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode')))
    assert m.nu==29 and m.neq==0 and not any(m.body_mocapid>=0)
    return m,surface

def chart(surface,q,v,where,frame):
    """Observation only. No write access to MjData, no change to simulation state."""
    sb=surface.project(q[36:39])
    sp=surface.project(q[:3])
    sa=sp+(sb-sp)*where
    ang=surface.angle(sa)
    origin=surface.origin(sa)
    R=ry(ang)
    qc=q.copy()
    vc=v.copy()
    # qvel angular vectors for free joints are in each body's local frame.
    for i,j in ((0,0),(36,35)):
        qc[i:i+3]=R@(q[i:i+3]-origin)
        vc[j:j+3]=R@v[j:j+3]
        mj.mju_mulQuat(qc[i+3:i+7],qy(ang),q[i+3:i+7])
    if frame=='split':
        # Express the root and ball at their own tangent heights. Unlike 'local',
        # this uses the known local terrain frame at both stations.
        qc[2]=surface.frame(sp)[1][:,2]@(q[:3]-surface.origin(sp))
        qc[38]=surface.frame(sb)[1][:,2]@(q[36:39]-surface.origin(sb))
    elif frame=='fixed':
        qc[:]=q;vc[:]=v
    elif frame!='local':raise ValueError(frame)
    return qc,vc,sp,sb,ang

def arc(surface,p,radius=.72):
    station=surface.project(p)
    return station-radius*surface.angle(station)

def arcs(surface,points,radius=.72):
    return np.asarray([arc(surface,p,radius) for p in points])

def profile_for(grade):
    if grade.get('kind')=='arc_crest':
        from .crest_scene import profile
        return profile(grade)
    return Surface(Grade(**grade))

def terrain_metrics(grade,q,end,radius):
    surface=profile_for(grade)
    pts=np.vstack([q[:,36:39],end[36:39]])
    x=arcs(surface,pts,radius)
    arc=x-x[0]
    c=surface.g.initial_deg*np.pi/180.
    h=pts@np.array([np.sin(c),0.,np.cos(c)])
    s=surface.project(pts[-1])
    return arc,float(h[-1]-h[0]),float(np.degrees(surface.angle(s))+surface.g.initial_deg)
