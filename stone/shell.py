"""High-resolution native replay and a tessellated, shallow-concave palm."""
import math
import numpy as np
from .model import fmt, SIDES

def retile(root,cfg):
    """Replace the nine spherical pad samples with nine true, tangent boxes."""
    assert cfg.pads==9
    for side in SIDES:
        link=root.find(".//body[@name='"+side+"_wrist_yaw_link']")
        link.find("geom[@name='"+side+"_mount']").attrib.update(size='.020 .054 .042',pos='.061 0 0')
        ygap,zgap=.1071/3,.0824/3
        for i in range(9):
            y=(i//3-1)*ygap
            z=(i%3-1)*zgap
            R=cfg.radius
            length=math.sqrt(R*R-y*y-z*z)
            inward=np.array([length,-y,-z])/R
            quat=np.array([1.+inward[0],0.,-inward[2],inward[1]])
            quat/=np.linalg.norm(quat)
            c=np.array([.105+R-length,y,z])-.013*inward
            name=side+'_pad_'+str(i)
            geom=link.find("geom[@name='"+name+"']")
            geom.attrib.update(type='box',pos=fmt(c),quat=fmt(quat),
                               size=fmt([.013,(ygap-.00028)*.5,(zgap-.00028)*.5]))
            pair=root.find("contact/pair[@geom1='"+name+"'][@geom2='stone']")
            pair.attrib.update(solref=fmt([cfg.compliance,.980198944826]),
                               solimp=".792506829621 .926743681667 .00190866526891")

def replace_proxies(root,cfg,pair):
    """Use convex hulls of the visible links instead of sphere/capsule guards."""
    con=root.find('contact')
    assert len(root.findall('.//worldbody//geom[@mesh]'))>28
    keep=set(['floor','stone'])
    if cfg.vest:keep.add('chest_pad')
    for side in SIDES:
        keep.add(side+'_foot')
        keep.add(side+'_mount')
        keep.update((side+'_pad_'+str(i)) for i in range(9))
    for g in list(con):
        if g.get('geom1') not in keep or g.get('geom2') not in keep:con.remove(g)
    for g in root.findall('.//worldbody//geom[@mesh]'):
        n=g.get('mesh')
        name='shell_'+n
        g.attrib.update(name=name,contype='0',conaffinity='0')
        pair(name,'stone',cfg.body_mu,3,cfg.body_tau)
        if not n.endswith('_ankle_roll_link'):
            pair(name,'floor',.4,3,.008)
    for side in SIDES:
        affected=['shell_'+side+'_'+k+'_link' for k in ('shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw')]+[side+'_mount']
        targets=['torso_link','logo_link','pelvis_contour_link',side+'_hip_yaw_link',side+'_knee_link']
        if cfg.head:targets.append('head_link')
        for n in affected:
            for k in targets:
                pair(n,'shell_'+k,dim=1,tc=.006)
    for l in ('wrist_pitch','wrist_yaw','elbow'):
        for r in ('wrist_pitch','wrist_yaw','elbow'):
            pair('shell_left_'+l+'_link','shell_right_'+r+'_link',dim=1,tc=.006)
    pair('shell_left_knee_link','shell_right_knee_link',dim=1,tc=.006)
    opt=root.find("option")
    opt.attrib.update(integrator='implicitfast',iterations='35',ls_iterations='16',
                      tolerance='1e-10',ccd_iterations='75',ccd_tolerance='1e-9')
