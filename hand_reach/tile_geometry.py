"""Planar tile approximation to a shallow, 0.72 m concave palm.

Every rigid tile has its own sphere/box contact patch in MuJoCo. A rigid
box/ball pair still contributes one normal contact, not an area-pressure law.
The envelope includes the extra width induced by tilting the back corners.
"""
import itertools, math
import numpy as np
import xml.etree.ElementTree as ET
DIMS={6:(3,2),9:(3,3),12:(4,3),15:(5,3),20:(5,4),30:(6,5)}
def fmt(x):return ' '.join(f'{v:.12g}' for v in x)
def tangent_layout(op,R=.72):
    ny,nz=DIMS[op.count]
    width,height=op.tile_width,op.tile_height
    pitch_y,pitch_z=width/ny,height/nz
    hy,hz=.5*(pitch_y-op.tile_gap),.5*(pitch_z-op.tile_gap)
    for iy,iz in itertools.product(range(ny),range(nz)):
        y=pitch_y*(iy+.5-.5*ny)
        z=pitch_z*(iz+.5-.5*nz)
        xoffset=math.sqrt(R*R-y*y-z*z)
        n=np.array([xoffset,-y,-z])/R
        p=np.array([.105+R-xoffset,y,z])
        quat=np.array([1.+n[0],0.,-n[2],n[1]])
        quat/=np.linalg.norm(quat)
        thick=op.tile_thickness
        # Preserve the exact tangent when the nominal normal meets +X.
        center=p-(.5*thick)*n
        yield center,quat,np.array([.5*thick,hy,hz]),p,n
def add_tiles(wrist,con,side,op,sc):
    for j,(center,quat,half,_,_) in enumerate(tangent_layout(op,sc.R)):
        name=side+'_pad_'+str(j)
        ET.SubElement(wrist,'geom',name=name,type='box',size=fmt(half),pos=fmt(center),quat=fmt(quat),
                      contype='16',conaffinity='2',mass='0',rgba='.13 .57 .56 1')
        ET.SubElement(con,'pair',name=name+'_ball',geom1=name,geom2='ball',
                      condim='3',friction=fmt([sc.mu_palm]*2),solref=fmt([sc.pad_tau,op.damp_ratio]),
                      solimp=op.solimp)
def envelope(op,R=.72):
    from scipy.spatial.transform import Rotation
    vertices=[]
    edges=np.array(list(itertools.product([-1.,1.],repeat=3)))
    for center,quat,half,p,n in tangent_layout(op,R):
        verts=Rotation.from_quat(np.roll(quat,-1)).apply(edges*half)+center
        vertices.append(verts)
    pts=np.vstack(vertices)
    return 1000.*np.vstack((pts.min(axis=0),pts.max(axis=0),np.ptp(pts,axis=0)))
