"""Nine flat facets tangent to the nominal 720 mm radius stone.

Geometry and contact calibration from hand_reach/tile_geometry.py and
hand_reach/outputs/tile9_calibration.json. The assembly is kept local to the
ramp demo to reproduce it without importing the other experimental scripts.
"""
import math,itertools
import xml.etree.ElementTree as ET
import numpy as np

CALIBRATED_TAU=.018644495991675683
DAMP=.9801989448258793
IMPEDANCE='0.792506829621 0.926743681667 0.00190866526891'
WIDTH=.1071
HEIGHT=.0824
THICKNESS=.026
SEPARATION=.00028

def fmt(data):return ' '.join(f'{v:.12g}' for v in data)

def tile_assembly(xml,scene):
    if abs(scene.R-.72)>1.e-10:raise ValueError('This calibration is for R=.72 only')
    contact=xml.find('contact')
    for child in list(contact):
        if any('_pad_' in child.get(key,'') for key in ('geom1','geom2')):
            contact.remove(child)
    for side in ('left','right'):
        wrist=xml.find(f".//body[@name='{side}_wrist_yaw_link']")
        for child in list(wrist.findall('geom')):
            if '_pad_' in child.get('name',''):wrist.remove(child)
        half=[.5*THICKNESS,.5*(WIDTH/3.-SEPARATION),.5*(HEIGHT/3.-SEPARATION)]
        for i,(a,b) in enumerate(itertools.product((-1,0,1),repeat=2)):
            y=a*WIDTH/3.;z=b*HEIGHT/3.
            v=math.sqrt(scene.R**2-y*y-z*z)
            normal=np.array([v,-y,-z])/scene.R
            q=np.array([1.+normal[0],0.,-normal[2],normal[1]])
            q/=np.linalg.norm(q)
            center=np.array([.105+scene.R-v,y,z])-half[0]*normal
            label=f'{side}_pad_{i}'
            ET.SubElement(wrist,'geom',name=label,type='box',size=fmt(half),quat=fmt(q),pos=fmt(center),
                          mass='0',contype='16',conaffinity='2',rgba='.13 .57 .56 1')
            ET.SubElement(contact,'pair',name=label+'_ball',geom1=label,geom2='ball',
                          condim='3',friction=fmt([scene.mu_palm]*2),solref=fmt([scene.pad_tau,DAMP]),
                          solimp=IMPEDANCE)
    return xml
