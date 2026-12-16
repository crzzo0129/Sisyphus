"""Build a sloped-coordinate G1 + ball model using an unmodified source asset tree."""
from dataclasses import dataclass
from pathlib import Path
import os
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs'
ASSETS = Path(os.environ.get('SISYPHUS_ASSETS',ROOT.parent.parent / 'Sisyphus' / 'assets')).resolve()
XML = ASSETS / 'playground_g1' / 'xmls' / 'g1_mjx_feetonly.xml'
MESHES = ASSETS / 'unitree_g1' / 'assets'
SIDES = ('left', 'right')

@dataclass
class Scene:
    slope: float = 12.
    mass: float = 30.
    R: float = .72
    kappa: float = .4
    mu_palm: float = .28
    mu_sole: float = .85
    mu_ball: float = .80
    rolling: float = .015
    dt: float = .002
    pad_tau: float = .012
    sole_tau: float = .006
    ball_tau: float = .006
    ball_imp: float = .95
    self_collision: bool = False

    @property
    def gravity(self):
        th = np.deg2rad(self.slope)
        return -9.81*np.array([np.sin(th),0,np.cos(th)])

def vec(x):
    return ' '.join(f'{a:.10g}' for a in x)

def build_xml(scene, assets=ASSETS):
    cfg = scene
    src = Path(assets)
    tree = ET.parse(src / 'playground_g1' / 'xmls' / 'g1_mjx_feetonly.xml')
    root = tree.getroot()
    opt = root.find('option')
    opt.attrib.update(timestep=str(cfg.dt), gravity=vec(cfg.gravity), cone='elliptic',
                      integrator='implicitfast', iterations='30', ls_iterations='15', tolerance='1e-10')
    for el in root.findall('.//asset/mesh'):
        el.set('file', str(src / 'unitree_g1' / 'assets' / Path(el.get('file')).name))
    world = root.find('worldbody')
    # Keep the original active foot boxes. Mesh-backed collision uses a convex
    # representation of each visible link with its own local transform.
    for body in root.findall('.//body'):
        name = body.get('name')
        seen = set()
        for g in body.findall('geom'):
            attr = g.attrib
            if g.get('class') == 'foot':
                attr.update(contype='4',conaffinity='0',condim='3')
                continue
            if g.get('class') == 'collision' or g.get('mesh','').endswith('rubber_hand'):
                body.remove(g)
                continue
            if g.get('mesh'):
                key = (g.get('mesh'),g.get('pos'),g.get('quat'))
                if key in seen:
                    body.remove(g)
                    continue
                seen.add(key)
                # mask 1 = stone, 2 = floor, 4 = feet, 8 = checked shell
                mask='1' if name.endswith('_ankle_roll_link') else '3'
                attr.update(name='shell_'+g.get('mesh'),contype='8',conaffinity=mask,
                            friction='.18 .002 .001',condim='3')
    for old in list(root.find('contact')):
        root.find('contact').remove(old)
    con = root.find('contact')
    ET.SubElement(world, 'geom', name='floor', type='plane', size='25 8 .05', contype='2',
                  conaffinity='0', condim='3', rgba='.31 .33 .35 1')
    sphere = ET.SubElement(world, 'body', name='boulder', pos=vec([1.3,0,cfg.R]))
    ET.SubElement(sphere, 'freejoint', name='boulder_free')
    ET.SubElement(sphere, 'inertial', pos='0 0 0', mass=str(cfg.mass),
                  diaginertia=vec([cfg.mass*cfg.R**2*cfg.kappa]*3))
    ET.SubElement(sphere,'geom',name='ball',type='sphere',size=vec([cfg.R]),contype='1',
                  conaffinity='4',friction='.18 .002 .001',condim='3',rgba='.73 .50 .29 1')
    ET.SubElement(con,'pair',name='ball_ground',geom1='ball',geom2='floor',condim='6',
                  friction=vec([cfg.mu_ball,cfg.mu_ball,.005,cfg.rolling,cfg.rolling]),
                  solref=vec([cfg.ball_tau,1]), solimp=vec([cfg.ball_imp,min(.99,cfg.ball_imp+.05),.001]))
    for side in SIDES:
        wrist = root.find(f".//body[@name='{side}_wrist_yaw_link']")
        foot = root.find(f".//body[@name='{side}_ankle_roll_link']")
        wrist.find(f"site[@name='{side}_palm']").set('pos','.105 0 0')
        ET.SubElement(foot,'site',name=side+'_sole',pos='.04 0 -.037')
        ET.SubElement(con,'pair',name=side+'_foot_floor',geom1=side+'_foot',geom2='floor',
                      condim='3', friction=vec([cfg.mu_sole]*2), solref=vec([cfg.sole_tau,1]),
                      solimp='.95 .99 .001')
        ET.SubElement(wrist, 'geom', name=side+'_bracket', type='box', mass='0',
                      pos='.061 0 0', size='.020 .054 .042', rgba='.17 .20 .22 1',
                      contype='16', conaffinity='3', condim='3')
        # Exactly tangent to a 0.72 m radius sphere in the pad's nominal pose.
        points = [(0.,0.),(-.04,-.027),(-.04,.027),(.04,-.027),(.04,.027),(0.,-.027),(0.,.027)]
        for i,(y,z) in enumerate(points):
            r=.015
            x=.105+.72-np.sqrt((.72+r)**2-y*y-z*z)
            gname=f'{side}_pad_{i}'
            ET.SubElement(wrist, 'geom', name=gname, type='sphere', size=str(r),
                          pos=vec([x,y,z]), contype='16', conaffinity='2', mass='0',
                          rgba='.13 .57 .56 1')
            ET.SubElement(con,'pair',name=gname+'_ball',geom1=gname,geom2='ball',
                          condim='3',friction=vec([cfg.mu_palm]*2),solref=vec([cfg.pad_tau,1]),
                          solimp='.83 .96 .002')
        for target in (side+'_hip_yaw_link',side+'_knee_link','torso_link','head_link'):
            ET.SubElement(con,'pair',geom1=side+'_bracket',geom2='shell_'+target,condim='1')
    ET.SubElement(con,'pair',geom1='left_foot',geom2='right_foot',condim='1')
    ET.SubElement(con,'pair',geom1='left_bracket',geom2='right_bracket',condim='1')
    if cfg.self_collision:
        # The source XML includes only a small set of self-collision pairs.
        # Check upper arm, elbow and distal links against the trunk and legs.
        # Palm bracket/torso, bracket/head, and bracket/knee pairs already exist.
        for side in SIDES:
            arm_links = [f'shell_{side}_{link}_link' for link in
                         ('shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw')]
            for a in arm_links:
                for b in ['shell_torso_link','shell_logo_link','shell_head_link','shell_pelvis_contour_link',
                          f'shell_{side}_hip_yaw_link',f'shell_{side}_knee_link']:
                    ET.SubElement(con,'pair',geom1=a,geom2=b,condim='1',solref='.006 1',solimp='.95 .99 .001')
        for a in ['elbow','wrist_pitch','wrist_yaw']:
            for b in ['elbow','wrist_pitch','wrist_yaw']:
                ET.SubElement(con,'pair',geom1=f'shell_left_{a}_link',geom2=f'shell_right_{b}_link',
                              condim='1',solref='.006 1',solimp='.95 .99 .001')
    ret = ET.tostring(root,encoding='unicode')
    return ret

def make(scene=None):
    m = mj.MjModel.from_xml_string(build_xml(scene or Scene()))
    assert (m.nq,m.nv,m.nu) == (43,41,29)
    return m
