"""Build a matched training and rendering model from the Playground G1 XML.

Units are SI. +x is uphill, +y is left and +z is the outward ramp normal.
All inertial elements of the G1 are explicit. Geometries added to links
approximate exterior surfaces only. A headless proxy retains torso inertia.
"""
from dataclasses import dataclass
import os, math
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj

BASE = Path(__file__).resolve().parents[1]
SIDES = ('left','right')

@dataclass
class Scene:
    slope: float = 12.
    mass: float = 30.
    radius: float = .72
    kappa: float = .4
    hand_mu: float = .55
    body_mu: float = .35
    shoe_mu: float = .85
    ball_mu: float = .80
    rolling: float = .015
    wrist: float = 2.
    head: bool = True
    dt: float = .004
    iterations: int = 6
    pads: int = 9
    damping: float = .60
    compliance: float = .012
    sole_tau: float = .020
    ball_tau: float = .012
    self_contact: bool = True
    visual: bool = False
    collision: str = 'simple'
    pad_shape: str = 'sphere'
    body_tau: float = .012
    torso_mesh: bool = False
    vest: bool = False
    shear_tau: float = 0.
    matched: bool = False
    course: dict | None = None
    pivot: dict | None = None

def assets_path():
    if 'G1_ASSETS' in os.environ:
        return Path(os.environ['G1_ASSETS']).resolve()
    return BASE.parent/'Sisyphus/assets'

def fmt(x):
    return ' '.join(f'{k:.11g}' for k in x)

def dims(m):
    assert (m.nq,m.nv,m.nu)==(43,41,29)
    assert all(m.joint(i+1).name==m.actuator(i).name for i in range(29))
    assert all(m.joint(i+1).qposadr[0]==i+7 for i in range(29))
    assert m.joint(30).name=='boulder_free'
    return m

def scene_xml(cfg):
    if cfg.collision=='shell':
        from dataclasses import replace
        cfg=replace(cfg,visual=True)
    assets = assets_path()
    root = ET.parse(assets/'playground_g1/xmls/g1_mjx_feetonly.xml').getroot()
    root.set("model","sisyphus")
    beta = math.radians(cfg.slope)
    opt = root.find('option')
    opt.attrib.update(timestep=str(cfg.dt),iterations=str(cfg.iterations),ls_iterations='14',
                      integrator='Euler', cone='elliptic', solver='Newton', jacobian='dense',
                      gravity=fmt([-9.81*math.sin(beta),0,-9.81*math.cos(beta)]))
    for child in list(opt):
        opt.remove(child)
    for tag in ('sensor','keyframe','contact','statistic','visual'):
        for el in root.findall(tag): root.remove(el)
    ET.SubElement(root,'statistic',extent='3',center='0 0 1')
    vis = ET.SubElement(root,'visual')
    ET.SubElement(vis,'global',offwidth='1920',offheight='1080',fovy='38')
    ET.SubElement(vis,'quality',shadowsize='4096',offsamples='4')
    ET.SubElement(vis,'map',znear='.008',zfar='100',shadowscale='1.5')
    ET.SubElement(vis,'headlight',ambient='.38 .39 .43',diffuse='.58 .58 .56',specular='.19 .19 .18')
    asset = root.find('asset')
    world = root.find('worldbody')
    for x in list(world.findall('light')): world.remove(x)
    moving_shell={'torso_link','logo_link','head_link'} if cfg.head else {'torso_link'}
    for x in list(asset.findall('mesh')):
        if (cfg.visual or (cfg.torso_mesh and x.get("name") in moving_shell)) and 'rubber_hand' not in x.get('name','') and (cfg.head or x.get("name")!="head_link"):
            x.set("file",str(assets/'unitree_g1/assets'/Path(x.get('file')).name))
        else: asset.remove(x)
    for body in root.findall('.//worldbody//body'):
        seen=set()
        for geom in list(body.findall('geom')):
            name = geom.get('mesh','')
            if geom.get('class')=='foot':
                geom.attrib.update(rgba='.09 .12 .15 1',group='3')
                continue
            if geom.get('class')!='visual' or (not cfg.visual and not (cfg.torso_mesh and name in moving_shell)) or 'rubber_hand' in name or (not cfg.head and name=='head_link') or (name and name in seen):
                body.remove(geom)
                continue
            seen.add(name)
        for site in body.findall('site'):
            body.remove(site)
        for cam in body.findall('camera'):
            body.remove(cam)
    for a in root.findall('actuator/position'):
        if 'wrist_' in a.get('joint') and cfg.wrist!=2.0:
            a.set('kp',str(cfg.wrist))
            a.set('kv',str(max(0.,cfg.damping-.2)))
    pairs = ET.SubElement(root,'contact')
    def pair(a,b,mu=.4,dim=3,tc=.012,rolling=0.):
        kw=dict(geom1=a,geom2=b,condim=str(dim),friction=fmt([mu,mu,.005,rolling,rolling]),
                solref=fmt([tc,1]),solimp='.90 .95 .002')
        ET.SubElement(pairs,'pair',**kw)
    ET.SubElement(world,'geom',name='floor',type='plane',size='0 0 .1',contype='0',conaffinity='0',rgba='.29 .34 .35 1')
    if cfg.visual:
        ET.SubElement(world,'light',pos='1 -3 7',dir='.12 .25 -1',diffuse='.92 .84 .71',specular='.3 .3 .27',type='directional',castshadow='true')
    ball=ET.SubElement(world,'body',name='boulder',pos=fmt([1.25,0,cfg.radius]))
    ET.SubElement(ball,'freejoint',name='boulder_free')
    I=cfg.kappa*cfg.mass*cfg.radius**2
    ET.SubElement(ball,'inertial',pos='0 0 0',mass=str(cfg.mass),diaginertia=fmt([I]*3))
    ET.SubElement(ball,'geom',type='sphere',size=str(cfg.radius),name='stone',
                  contype='0',conaffinity='0',rgba='.53 .33 .21 1')
    if cfg.rolling>0: pair('floor','stone',cfg.ball_mu,6,cfg.ball_tau,cfg.rolling)
    else: pair('floor','stone',cfg.ball_mu,3,.012)
    def link(name):
        b=root.find(".//body[@name='"+name+"']")
        if b is None: raise KeyError(name)
        return b
    def proxy(body,name,x,r,y=None,style=None):
        attrs=dict(name=name,mass='0',type='sphere' if y is None else 'capsule',size=str(r),
                   group='3',contype='0',conaffinity='0',rgba='.15 .45 .72 .25')
        if y is None: attrs['pos']=fmt(x)
        else: attrs['fromto']=fmt([*x,*y])
        if style: attrs.update(style)
        ET.SubElement(link(body),'geom',**attrs)
        pair(name,'stone',cfg.body_mu,3,cfg.body_tau)
        pair(name,'floor',.5)
    proxy('pelvis','guard_pelvis',(0,-.035,-.079),.059,(0,.035,-.079))
    proxy('torso_link','guard_waist',(0,0,.035),.055,(0,0,.14))
    proxy('torso_link','guard_torso',(.008,-.032,.162),.071,(.008,.032,.162))
    proxy('torso_link','guard_chest',(.006,-.038,.227),.068,(.006,.038,.227))
    proxy('torso_link','guard_sternum',(-.003,-.032,.255),.059,(-.003,.032,.255))
    if cfg.head: proxy('torso_link','guard_head',(.009,0,.345),.071,(.009,0,.415))
    for side,sign in zip(SIDES,(1,-1)):
        def add(b,k,x,r,y=None):
            proxy(side+'_'+b+'_link',side+'_'+k,x,r,y)
        add('hip_roll','hip',(.018,0,0),.046,(.026,0,-.086))
        add('hip_yaw','thigh',(.006,0,-.044),.044,(-.077,0,-.176))
        add('knee','shin',(.008,0,0),.038,(.026,0,-.24))
        add('shoulder_pitch','shoulder',(.001,.038*sign,0),.034)
        add('shoulder_roll','deltoid',(.003,.005*sign,0),.035,(.002,0,-.073))
        add('shoulder_roll','shoulder_tip',(.029,.0155*sign,.005),.0185)
        add('shoulder_roll','shoulder_back',(-.029,.0155*sign,.005),.0185)
        add('shoulder_yaw','arm',(.002,0,-.002),.032,(.015,0,-.075))
        add('elbow','forearm',(.004,0,-.008),.031,(.095,0,-.008))
        add('wrist_roll','cuff',(.008,0,0),.029,(.043,0,0))
        add('wrist_yaw','wrist',(-.007,0,0),.028,(.052,0,0))
        wrist=link(side+'_wrist_yaw_link')
        ET.SubElement(wrist,'site',name=side+'_pad',pos='.105 0 0',size='.002',group='5')
        ET.SubElement(wrist,'geom',name=side+'_mount',type='box',mass='0',size='.015 .049 .034',
                      pos='.058 0 0',rgba='.09 .18 .21 1',group='1',contype='0',conaffinity='0')
        pair(side+'_mount','stone',cfg.body_mu)
        pair(side+'_mount','floor',.45)
        for j,(y,z) in enumerate(((y,z) for y in (-.038,0,.038) for z in (-.027,0,.027))):
            if cfg.pads==5 and (j%2): continue
            r=.016
            x=.105-r+cfg.radius-math.sqrt(cfg.radius**2-y*y-z*z)
            name=side+'_pad_'+str(j)
            ET.SubElement(wrist,'geom',name=name,type='sphere',size=str(r),mass='0',pos=fmt([x,y,z]),
                          rgba='.08 .47 .46 1',group='1',contype='0',conaffinity='0')
            pair(name,'stone',cfg.hand_mu,3,cfg.compliance)
            pair(name,'floor',.45)
        foot=side+'_foot'
        pair(foot,'floor',cfg.shoe_mu,3,cfg.sole_tau)
        pair(foot,'stone',.18)
        if cfg.self_contact:
            for target in (side+'_thigh',side+'_hip','guard_chest','guard_torso'):
                pair(side+'_mount',target,dim=1)
            pair(side+'_forearm',side+'_thigh',dim=1)
            for part in ('arm','forearm','cuff'):
                for guard in ('guard_chest','guard_torso','guard_waist'):
                    pair(side+'_'+part,guard,dim=1)
    pair('left_foot','right_foot',dim=1)
    if cfg.self_contact:
        pair('left_mount','right_mount',dim=1)
        pair('left_shin','right_shin',dim=1)
    if cfg.vest:
        proxy('torso_link','chest_pad',(.088,-.045,.248),.043,(.088,.045,.248))
        for side in SIDES:
            for k in range(9):
                p=root.find(f"contact/pair[@geom1='{side}_pad_{k}'][@geom2='stone']")
                if p is not None:
                    p.set('solimp','.60 .94 .0025')
    if cfg.torso_mesh and cfg.collision!='shell':
        torso_geom=root.find(".//worldbody//geom[@mesh='torso_link']")
        torso_geom.attrib.update(name='shell_torso_link',contype='0',conaffinity='0')
        for pair_geom in list(pairs):
            if pair_geom.get('geom1') in ('guard_torso','guard_chest','guard_sternum','guard_waist') and pair_geom.get('geom2')=='stone':
                pairs.remove(pair_geom)
        pair('shell_torso_link','stone',cfg.body_mu,3,cfg.body_tau)
        if cfg.head:
            for n in ('logo_link','head_link'):
                g=root.find(".//worldbody//geom[@mesh='"+n+"']")
                g.attrib.update(name='shell_'+n,contype='0',conaffinity='0')
                pair('shell_'+n,'stone',cfg.body_mu,3,cfg.body_tau)
            for p in list(pairs):
                if p.get('geom1')=='guard_head' and p.get('geom2')=='stone':pairs.remove(p)
    if cfg.pad_shape=='tile':
        from .shell import retile
        retile(root,cfg)
    if cfg.collision=='shell':
        from .shell import replace_proxies
        replace_proxies(root,cfg,pair)
    if cfg.matched:
        for p in pairs:
            a,b=p.get('geom1'),p.get('geom2')
            if 'floor' not in (a,b):continue
            if 'stone' in (a,b):p.set('solimp','.90 .95 .001')
            if any(k in (a,b) for k in ('left_foot','right_foot')):
                p.set('solimp','.95 .99 .001')
    if cfg.shear_tau>0.:
        for p in pairs:
            a,b=p.get('geom1'),p.get('geom2')
            if 'stone' in (a,b) and any(k in (a,b) for k in ('chest_pad','shell_torso_link','shell_logo_link')):
                p.attrib.update(solimp='.80 .96 .0018',solreffriction=fmt([cfg.shear_tau,1.]))
    return ET.tostring(root,encoding='unicode')

def course_grade(cfg):
    if not cfg.course:return None
    g=cfg.course.copy()
    if g['kind']=='arc_crest':
        if cfg.slope!=g['initial_deg']:raise ValueError('The summit requires a horizontal deck')
        return g
    delta=g['final_deg']-g['initial_deg']
    # A gravity-randomized trial rotates the entire incline, preserving rise.
    g.update(initial_deg=cfg.slope,final_deg=cfg.slope+delta)
    return g

def build(cfg):
    if cfg.pivot:
        from .pivot import build as turn
        return turn(cfg)
    if cfg.course and cfg.course.get('kind')=='arc_crest':
        from .crest_scene import build as crest
        return crest(cfg)
    if cfg.course:
        from .hill import make
        return make(cfg,course_grade(cfg))[0]
    return dims(mj.MjModel.from_xml_string(scene_xml(cfg)))

def arm_pose():
    left=np.array([-.97006,.38103,.08874,.3272,-.31162,.38757,-.16529])
    return np.r_[left,left*np.array([1,-1,-1,1,-1,1,-1])]

def nominal(model, cfg, gap=.002, pitch=.20, knee=.57, ankle=-.62):
    d=mj.MjData(model)
    q=d.qpos
    q[:7]=[0.,0.,.73,math.cos(.5*pitch),0.,math.sin(.5*pitch),0.]
    q[7:19]=[(-pitch-knee-ankle),0,0,knee,ankle,0]*2
    q[19:22]=[0,0,.45-pitch]
    q[22:36]=arm_pose()
    q[36:]=[2.,0,cfg.radius,1.,0,0,0]
    mj.mj_forward(model,d)
    q[2] += .008-d.geom("left_foot").xpos[2]-.0008
    mj.mj_forward(model,d)
    onset=[]
    for side in SIDES:
        for i in range(9):
            if cfg.pads==5 and i%2: continue
            c=d.geom(side+'_pad_'+str(i)).xpos
            onset.append(c[0]+math.sqrt((cfg.radius+.016)**2-c[1]**2-(c[2]-cfg.radius)**2))
    q[36]=max(onset)+gap
    d.ctrl[:]=q[7:36]
    mj.mj_forward(model,d)
    return d

if __name__=="__main__":
    for show in (False,True):
        cfg=Scene(visual=show)
        m=build(cfg)
        d=nominal(m,cfg,gap=-.001)
        print(m.ngeom,m.npair,m.body_subtreemass[1],d.qpos[:7],d.qpos[36:39])
        print('foot',d.geom('left_foot').xpos,'pad',d.site('left_pad').xpos,'com',d.subtree_com[1])
        print([(m.geom(con.geom1).name,m.geom(con.geom2).name,round(float(con.dist),4)) for con in d.contact])
        print(m.actuator_gainprm[:,0])
