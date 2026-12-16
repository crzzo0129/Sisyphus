"""Static longitudinal transition from one inclined plane to another.

The simulator's axes are parallel to the lower plane. A single constant
gravity vector is used throughout the run. All changes in grade are made
through real MuJoCo geoms. The fitted surface has a C2 centerline; physics
uses contiguous box chords with a quantified discretization error.
"""
from dataclasses import dataclass,asdict
from copy import deepcopy
from pathlib import Path
import math
import xml.etree.ElementTree as ET
import numpy as np
from scipy.integrate import cumulative_simpson
from scipy.interpolate import CubicHermiteSpline
import mujoco as mj
from scene import build_xml,Scene,OUT,SIDES,ASSETS

@dataclass(frozen=True)
class Grade:
    initial_deg:float=12.
    final_deg:float=15.
    start:float=2.15
    length:float=3.2
    chords:int=24
    low:float=-2.5
    high:float=12.
    width:float=5.
    thickness:float=.20
    kind:str='boxes'

def ry(a):
    c,s=math.cos(a),math.sin(a)
    return np.array([[c,0.,s],[0.,1.,0.],[-s,0.,c]])

def qy(a):
    return np.array([math.cos(.5*a),0.,math.sin(.5*a),0.])

def as_text(v):
    return ' '.join(f'{f:.17g}' for f in v)

class Surface:
    def __init__(self,grade=Grade()):
        g=self.g=grade
        if g.length<=0 or g.chords<2 or g.start<=g.low or g.start+g.length>=g.high:
            raise ValueError('The transition must fit between positive lower and upper flat sections.')
        self.delta=math.radians(g.final_deg-g.initial_deg)
        self.end=g.start+g.length
        u=np.linspace(0.,1.,2049)
        ang=self.delta*(3*u**2-2*u**3)
        deriv=np.stack((np.cos(ang),np.zeros_like(u),np.sin(ang)),axis=-1)
        station=g.start+g.length*u
        pos=cumulative_simpson(deriv,x=station,axis=0,initial=0.)+np.array([g.start,0.,0.])
        self.spline=CubicHermiteSpline(station,pos,deriv)
        self.last=pos[-1]
        self.last_R=ry(-self.delta)
        self.knots=np.r_[g.low,np.linspace(g.start,self.end,g.chords+1),g.high]
        self.vertices=np.array([self.origin(s) for s in self.knots])
        diff=np.diff(self.vertices,axis=0)
        self.lengths=np.linalg.norm(diff,axis=1)
        self.tangents=diff/self.lengths[:,None]
        self.normals=self.tangents[:,[2,1,0]].copy()
        self.normals[:,0]*=-1
        self.angles=np.arctan2(diff[:,2],diff[:,0])

    def origin(self,s):
        if s<=self.g.start:return np.array([s,0.,0.])
        if s>=self.end:return self.last+(s-self.end)*self.last_R[:,0]
        return self.spline(s)

    def angle(self,s):
        if s<=self.g.start:return 0.
        if s>=self.end:return self.delta
        u=(s-self.g.start)/self.g.length
        return self.delta*u*u*(3.-2.*u)

    def curvature(self,s):
        u=(s-self.g.start)/self.g.length
        if not 0.<u<1.:return 0.
        return 6.*self.delta*u*(1.-u)/self.g.length

    def frame(self,s):
        return self.origin(s),ry(-self.angle(s))

    def point(self,s,offset=0.):
        c,R=self.frame(s)
        return c+offset*R[:,2]

    def project(self,p):
        """Nearest arc coordinate on the smooth surface. Valid near the terrain."""
        s=float(p[0])
        for _ in range(4):
            c,R=self.frame(s)
            diff=p-c
            step=(R[:,0]@diff)/max(.25,1.-self.curvature(s)*(R[:,2]@diff))
            s+=step
            if abs(step)<1.e-12:break
        return s

    def gap(self,xyz,radius):
        """Signed separation from all finite upper chord segments in the xz cross-section."""
        vec=np.asarray(xyz)[...,None,:]-self.vertices[:-1]
        along=np.einsum('...ij,ij->...i',vec,self.tangents)
        height=np.einsum('...ij,ij->...i',vec,self.normals)
        if self.g.kind=='planes':
            return np.min(height,axis=-1)-radius
        outside=along-np.clip(along,0.,self.lengths)
        return np.min(np.hypot(outside,height),axis=-1)-radius

    def quality(self):
        stations=np.linspace(self.g.start,self.end,1001)
        points=np.array([self.origin(x) for x in stations])
        err=np.interp(points[:,0],self.vertices[:,0],self.vertices[:,2])-points[:,2]
        return dict(chord_count=len(self.lengths),max_height_error_mm=float(1.e3*np.max(abs(err))),
                    max_adjacent_grade_change_deg=float(np.max(np.abs(np.rad2deg(np.diff(self.angles))))),
                    curvature_max_1pm=1.5*abs(self.delta)/self.g.length)

def floor_names(surface):
    return ['floor']+[f'grade_{i:03d}' for i in range(1,len(surface.lengths))]

def ramp_xml(cfg,surface,*,assets=ASSETS,probe=False,tile9=False):
    """Retain source geoms and collision pairs, replacing only the plane."""
    g=surface.g
    if abs(cfg.slope-g.initial_deg)>1.e-8:raise ValueError('Initial frame and gravity disagree.')
    xml=ET.fromstring(build_xml(cfg,assets))
    if tile9:
        from tiled_palm import tile_assembly
        tile_assembly(xml,cfg)
    w=xml.find('worldbody');con=xml.find('contact')
    f=w.find("./geom[@name='floor']");w.remove(f)
    fp=[p for p in con if 'floor' in (p.get('geom1'),p.get('geom2'))]
    if len(fp)!=3:raise RuntimeError('Expected ball and two sole pairs.')
    for p in fp:con.remove(p)
    if probe:
        # Probe is a separate no-robot model measuring the terrain alone.
        root=ET.Element('mujoco',model='free_roll_probe')
        root.append(deepcopy(xml.find('option')))
        world=ET.SubElement(root,'worldbody')
        world.append(deepcopy(w.find("./body[@name='boulder']")))
        xml=root;w=world;con=ET.SubElement(xml,'contact')
        fp=[p for p in fp if 'ball' in (p.get('geom1'),p.get('geom2'))]
    for j,label in enumerate(floor_names(surface)):
        fc=deepcopy(f)
        center=.5*(surface.vertices[j]+surface.vertices[j+1])-.5*g.thickness*surface.normals[j]
        fc.attrib.update(name=label,type='box',pos=as_text(center),quat=as_text(qy(-surface.angles[j])),
                         size=as_text([surface.lengths[j]*.5,g.width*.5,g.thickness*.5]))
        if g.kind=='planes':
            # Ascending grade is convex. Its chordal profile equals the
            # maximum of these affine faces. MuJoCo planes have infinite
            # collision extent, so there are no vertical joint faces, even
            # when a foot penetrates the compliant ground by a millimetre.
            if surface.delta<=0.:
                raise ValueError('The half-space representation requires strictly increasing grade.')
            center=.5*(surface.vertices[j]+surface.vertices[j+1])
            fc.attrib.update(type='plane',pos=as_text(center),
                             size=as_text([surface.lengths[j]*.5,g.width*.5,.1]))
        elif g.kind!='boxes':
            raise ValueError(g.kind)
        w.append(fc)
        for p in fp:
            q=deepcopy(p)
            if j:q.set('name',q.get('name')+f'_{j:03d}')
            key='geom1' if q.get('geom1')=='floor' else 'geom2'
            q.set(key,label)
            con.append(q)
    return ET.tostring(xml,encoding='unicode')

def make_ramp(cfg,surface,*,probe=False,tile9=False):
    m=mj.MjModel.from_xml_string(ramp_xml(cfg,surface,probe=probe,tile9=tile9))
    expect=(7,6,0) if probe else (43,41,29)
    assert (m.nq,m.nv,m.nu)==expect
    return m

def contact_labels(m,surface):
    floor=set(floor_names(surface))
    return ['floor' if m.geom(i).name in floor else m.geom(i).name for i in range(m.ngeom)]
