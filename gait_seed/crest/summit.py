"""Immutable hill capped by a convex mesh with a true horizontal deck.

The world axes equal the lower-plane axes. A single gravity vector gives
the lower grade. Rising chords overlap as affine faces, with their finite
upper ends buried under the straight approach to the rounded crest. The
straight upper slope, the smooth descending tangent and deck are one solid.
"""
from dataclasses import dataclass,asdict,replace
from copy import deepcopy
from pathlib import Path
import math,sys,json,os
import xml.etree.ElementTree as ET
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
BASE=Path(__file__).resolve().parent
OUT=BASE/'outputs'
sys.path.insert(0,str(BASE.parent))
import numpy as np
import mujoco as mj
from scipy.integrate import cumulative_simpson
from scipy.interpolate import CubicHermiteSpline
from scene import Scene,build_xml,ASSETS
from terrain import Grade,Surface,ry,qy,as_text
from tiled_palm import tile_assembly,CALIBRATED_TAU

@dataclass(frozen=True)
class Hill:
    initial_deg:float=12.
    high_deg:float=17.
    start:float=2.15
    length:float=3.2
    chords:int=16
    apex:float=7.65
    bend:float=4.0
    facets:int=128
    low:float=-2.5
    deck:float=5.
    width:float=5.
    thickness:float=.5
    top:str='mesh'
    ccd:float=1.e-6

class Summit:
    def __init__(self,h=Hill()):
        self.g=h
        if not 0.<h.initial_deg<=h.high_deg<35:raise ValueError('Invalid approach angles.')
        if min(h.bend,h.width,h.deck,h.thickness)<=0 or h.facets<12:raise ValueError('Invalid dimensions.')
        self.simple=h.initial_deg==h.high_deg
        self.begin=h.apex
        self.end=h.apex+h.bend
        self.high=self.end+h.deck
        if not self.simple and h.apex<h.start+h.length+.6:raise ValueError('Straight section too short.')
        self.lower=Surface(Grade(h.initial_deg,h.high_deg,h.start,h.length,h.chords,h.low,
                                 max(self.high,h.start+h.length+1.),h.width,h.thickness,'boxes'))
        self.delta=math.radians(h.high_deg-h.initial_deg)
        self.down=-math.radians(h.high_deg)
        self.end_angle=-math.radians(h.initial_deg)
        u=np.linspace(0.,1.,4097)
        s=h.apex+h.bend*u
        self.circular=h.top in ('arc','circlemesh')
        self.radius=-h.bend/self.down
        self.center=self.lower.origin(h.apex)-self.radius*ry(-self.delta)[:,2]
        a=self.delta+self.down*(u if self.circular else 3*u**2-2*u**3)
        v=np.stack((np.cos(a),np.zeros_like(u),np.sin(a)),axis=1)
        p=cumulative_simpson(v,x=s,axis=0,initial=0.)+self.lower.origin(h.apex)
        self.cap=CubicHermiteSpline(s,p,v)
        self.last=p[-1]
        self.tangent=ry(-self.end_angle)[:,0]
        self.mesh_start=h.low if self.simple else self.lower.end-1.1
        self.pre=0 if self.simple else h.chords+1
        front=np.array([]) if self.simple else self.lower.knots[:-1]
        self.knots=np.r_[front,np.linspace(h.apex,self.end,h.facets+1),self.high]
        if self.simple:self.knots=np.r_[h.low,self.knots]
        self.vertices=np.array([self.origin(float(x)) for x in self.knots])
        diff=np.diff(self.vertices,axis=0)
        self.lengths=np.linalg.norm(diff,axis=1)
        self.tangents=diff/self.lengths[:,None]
        self.normals=self.tangents[:,[2,1,0]].copy();self.normals[:,0]*=-1.
        self.angles=np.arctan2(diff[:,2],diff[:,0])
        self.faces=['floor']+[f'grade_{i:03d}' for i in range(1,self.pre)]+['summit'] if self.pre else ['summit']
        if h.top=='arc':self.faces=self.faces[:-1]+['straight','crown','plateau']
        if h.top=='tiles':self.faces=self.faces[:-1]+[f'top_{i:03d}' for i in range(h.facets+2)]
        self.cut_x=float(self.origin(self.begin-.08)[0])
        self.min_x=float(self.origin(h.low)[0])
        back=self.origin(self.begin)+(self.mesh_start-self.begin)*ry(-self.delta)[:,0]
        self.mesh_nodes=np.vstack([back,self.vertices[self.pre+1:]])
        if len(self.mesh_nodes)!=h.facets+3:raise AssertionError((len(self.mesh_nodes),self.pre))
        ux=np.diff(self.mesh_nodes,axis=0)
        if np.any(np.diff(np.arctan2(ux[:,2],ux[:,0]))>1.e-8):raise AssertionError('Nonconvex mesh.')

    def origin(self,s):
        if s<=self.begin:return self.lower.origin(s)
        if s>=self.end:return self.last+(s-self.end)*self.tangent
        return self.cap(s)

    def angle(self,s):
        if s<=self.begin:return self.lower.angle(s)
        if s>=self.end:return self.end_angle
        u=(s-self.begin)/self.g.bend
        return self.delta+self.down*(u if self.circular else u*u*(3.-2.*u))

    def curvature(self,s):
        if s<=self.begin:return self.lower.curvature(s)
        if s>=self.end:return 0.
        u=(s-self.begin)/self.g.bend
        return self.down*(1. if self.circular else 6.*u*(1.-u))/self.g.bend

    def frame(self,s):return self.origin(s),ry(-self.angle(s))

    def point(self,s,offset=0.):
        c,B=self.frame(s)
        return c+offset*B[:,2]

    def project(self,p):
        s=float(p[0])
        for _ in range(7):
            c,B=self.frame(s);d=p-c
            u=(B[:,0]@d)/max(.20,1.-self.curvature(s)*(B[:,2]@d))
            s+=u
            if abs(u)<1.e-12:break
        return s

    def scalar_height(self,x):
        return np.interp(x,self.vertices[:,0],self.vertices[:,2])

    def closest(self,xyz,batch=512):
        pts=np.asarray(xyz).reshape(-1,3)
        gaps=[];normal=[];inds=[]
        a=self.vertices[:-1];T=self.tangents;N=self.normals;L=self.lengths
        for j in range(0,len(pts),batch):
            x=pts[j:j+batch]
            dx=x[:,None,0]-a[None,:,0]
            dz=x[:,None,2]-a[None,:,2]
            u=np.clip(dx*T[:,0]+dz*T[:,2],0.,L)
            dx-=u*T[:,0];dz-=u*T[:,2]
            d2=dx*dx+dz*dz
            im=np.argmin(d2,axis=1);row=np.arange(len(x))
            d=np.sqrt(d2[row,im])
            n=np.column_stack((dx[row,im],np.zeros(len(x)),dz[row,im]))/np.maximum(1.e-12,d[:,None])
            gaps.append(d*np.where(x[:,2]>=self.scalar_height(x[:,0]),1.,-1.))
            normal.append(n);inds.append(im)
        distance=np.concatenate(gaps);n=np.vstack(normal)
        if self.g.top=='arc':
            vec=pts-self.center;vec[:,1]=0.
            m=(vec@ry(-self.delta)[:,0]>=0.)&(vec@self.tangent<=0.)
            radii=np.linalg.norm(vec[m],axis=1)
            distance[m]=radii-self.radius
            n[m]=vec[m]/radii[:,None]
        return distance,n,np.concatenate(inds)

    def gap(self,xyz,R):
        x=np.asarray(xyz)
        return (self.closest(x)[0]-R).reshape(x.shape[:-1])

    def quality(self):
        s=np.linspace(self.begin,self.end,4001);v=self.cap(s)
        error=self.scalar_height(v[:,0])-v[:,2]
        u=self.pre
        buried=[]
        for i in range(self.pre):
            p=self.vertices[i]
            z=p[2]+(self.cut_x-p[0])*math.tan(self.angles[i])
            buried.append(float(self.scalar_height(self.cut_x)-z))
        mesh0=self.mesh_nodes[0]
        if self.g.top=='arc':
            error=np.linalg.norm((v-self.center)[:,[0,2]],axis=1)-self.radius
        return dict(approach=self.lower.quality() if not self.simple else {},
              top_chords=0 if self.g.top=='arc' else self.g.facets,top_max_height_error_mm=float(abs(error).max()*1.e3),
              top_max_grade_jump_deg=0. if self.g.top=='arc' else float(np.rad2deg(abs(np.diff(self.angles[u:])).max())),
              max_top_curvature_per_m=(1. if self.circular else 1.5)*abs(self.down)/self.g.bend,
              surface_type=self.g.top,
              min_lower_end_burial_mm=1.e3*min(buried) if buried else None,
              upper_start_burial_mm=1.e3*float(self.scalar_height(mesh0[0])-mesh0[2]) if buried else None,
              deck_grade_deg=float(np.rad2deg(self.angles[-1]))+self.g.initial_deg)

    def hull_points(self):
        top=self.mesh_nodes.copy()
        bottom=top[[0,-1]].copy()
        bottom[:,2]=top[:,2].min()-self.g.thickness
        front=np.vstack((top,bottom));back=front.copy()
        front[:,1]=-self.g.width/2.;back[:,1]=self.g.width/2.
        return np.vstack([front,back])

def configuration(h=Hill()):
    return Scene(slope=h.initial_deg,mass=30.,self_collision=True,pad_tau=CALIBRATED_TAU,
                 ball_imp=.90,ball_tau=.016)

def xml_for(surf,cfg=None,probe='',assets=ASSETS):
    h=surf.g
    cfg=cfg or configuration(h)
    assert cfg.slope==h.initial_deg
    full=ET.fromstring(build_xml(cfg,assets))
    tile_assembly(full,cfg)
    world=full.find('worldbody');pairs=full.find('contact')
    floor=world.find("./geom[@name='floor']");world.remove(floor)
    prior=[p for p in pairs if 'floor' in (p.get('geom1'),p.get('geom2'))]
    assert len(prior)==3
    for p in prior:pairs.remove(p)
    root=full
    if probe:
        root=ET.Element('mujoco',model='summit_probe')
        root.append(deepcopy(full.find('option')))
        ET.SubElement(root,'asset')
        w=ET.SubElement(root,'worldbody')
        pairs=ET.SubElement(root,'contact')
        if probe=='ball':
            w.append(deepcopy(world.find("./body[@name='boulder']")))
            prior=[p for p in prior if 'ball' in (p.get('geom1'),p.get('geom2'))]
        elif probe=='sole':
            b=ET.SubElement(w,'body',name='sole');ET.SubElement(b,'freejoint')
            ET.SubElement(b,'geom',name='left_foot',type='box',size='.09 .03 .008',mass='1',
                          contype='4',conaffinity='0',condim='3')
            prior=[p for p in prior if 'left_foot' in (p.get('geom1'),p.get('geom2'))]
        else:raise KeyError(probe)
        world=w
    if h.ccd!=1.e-6:
        root.find('option').attrib.update(ccd_tolerance=str(h.ccd),ccd_iterations='100')
    if h.top in ('mesh','circlemesh'):
        verts=surf.hull_points()
        ET.SubElement(root.find('asset'),'mesh',name='summit_hull',vertex=as_text(verts.ravel()),
                      inertia='convex')
    elif h.top not in ('tiles','arc'):raise KeyError(h.top)
    for i,label in enumerate(surf.faces):
        f=deepcopy(floor)
        if label=='summit':
            f.attrib.pop('size',None)
            f.attrib.update(name=label,type='mesh',mesh='summit_hull')
        elif label=='crown':
            f.attrib.update(name=label,type='cylinder',pos=as_text(surf.center),
                            quat=as_text([math.sqrt(.5),-math.sqrt(.5),0.,0.]),
                            size=as_text([surf.radius,.5*h.width]))
        elif label in ('straight','plateau'):
            j=surf.pre if label=='straight' else len(surf.angles)-1
            start,end=surf.mesh_nodes[:2] if label=='straight' else surf.mesh_nodes[-2:]
            mid=.5*(start+end)-.5*h.thickness*surf.normals[j]
            f.attrib.update(name=label,type='box',pos=as_text(mid),quat=as_text(qy(-surf.angles[j])),
                            size=as_text([.5*np.linalg.norm(end-start),h.width*.5,.5*h.thickness]))
        elif label.startswith('top_'):
            a=surf.angles[i]
            start,end=surf.mesh_nodes[i-surf.pre:i-surf.pre+2]
            mid=.5*(start+end)-.5*h.thickness*surf.normals[i]
            f.attrib.update(name=label,type='box',pos=as_text(mid),quat=as_text(qy(-a)),
                            size=as_text([.5*np.linalg.norm(end-start),h.width*.5,.5*h.thickness]))
        else:
            a=surf.angles[i]
            dx=surf.cut_x-surf.min_x
            t=surf.tangents[i]
            p=surf.vertices[i]
            mid=p+t*((.5*(surf.cut_x+surf.min_x)-p[0])/t[0])-.5*h.thickness*surf.normals[i]
            f.attrib.update(name=label,type='box',pos=as_text(mid),quat=as_text(qy(-a)),
                            size=as_text([.5*dx/t[0],h.width*.5,.5*h.thickness]))
        world.append(f)
        for p in prior:
            c=deepcopy(p);key='geom1' if c.get('geom1')=='floor' else 'geom2'
            c.set(key,label)
            if i:c.set('name',p.get('name')+f'_{i:03d}')
            pairs.append(c)
    return ET.tostring(root,encoding='unicode')

def make(surf,cfg=None,probe=''):
    m=mj.MjModel.from_xml_string(xml_for(surf,cfg,probe=probe))
    assert (m.nq,m.nv,m.nu)==((7,6,0) if probe else (43,41,29))
    return m

def labels(m,surf):
    return ['floor' if m.geom(i).name in surf.faces else m.geom(i).name for i in range(m.ngeom)]

if __name__=='__main__':
    for h in [Hill(),Hill(initial_deg=17.,apex=3.)]:
        s=Summit(h)
        print(s.quality())
        for mode in ['sole','ball','']:
            m=make(s,probe=mode);print(mode,m.nq,m.ngeom,m.nmesh)
