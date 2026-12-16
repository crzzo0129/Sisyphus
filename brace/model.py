"""G1 on an inclined coordinate frame, with explicit exterior contacts.

Uses the original Playground inertials, joints, drives, feet and unscaled mesh
assets. The headless variant removes both the head's geometry and appearance.
The source model has a lumped torso inertia, which is left untouched.
"""
from __future__ import annotations
import os
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
from pathlib import Path
from dataclasses import dataclass
from xml.etree import ElementTree as ET
import math
import mujoco as mj
import numpy as np

HERE = Path(__file__).resolve().parent
_local_assets=HERE.parent / "assets"
_default_assets=_local_assets if (_local_assets/"playground_g1").exists() else HERE.parent.parent / "Sisyphus" / "assets"
ASSET = Path(os.environ.get("G1_ASSETS", _default_assets))
XML = ASSET / "playground_g1" / "xmls" / "g1_mjx_feetonly.xml"
MESHDIR = ASSET / "unitree_g1" / "assets"
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
R = 0.72
MU_FOOT, MU_GROUND, MU_BRACE, MU_HAND = .85, .80, .18, .28

@dataclass(frozen=True)
class Case:
    mode: str = "chest"
    slope: float = 12.
    mass: float = 30.
    head: bool = False
    vest: bool = False
    pads: bool = False
    backguard: bool = False

    @property
    def key(self):
        return f"{self.mode}_{int(self.head)}h_{self.slope:g}deg_{self.mass:g}kg"+("_vest" if self.vest else "")

    @property
    def back(self):
        return self.mode == "back"

    @property
    def theta(self):
        return math.radians(self.slope)

def fmt(v):
    return " ".join(f"{float(i):.12g}" for i in v)

def build(case: Case, physics=True, dt=.002, brace_pair=None):
    xml = ET.parse(XML).getroot()
    for mesh in list(xml.find("asset").findall("mesh")):
        if "rubber_hand" in mesh.get("name") or (not case.head and mesh.get("name")=="head_link"):
            xml.find("asset").remove(mesh)
        else:
            mesh.set("file",str(MESHDIR / Path(mesh.get("file")).name))
    xml.find("option").attrib.update(
        gravity=fmt([-9.81*math.sin(case.theta),0,-9.81*math.cos(case.theta)]),
        timestep=str(dt),integrator="implicitfast",cone="elliptic",
        iterations="55",ls_iterations="20",tolerance="1e-10",
        ccd_iterations="100",ccd_tolerance="1e-10")
    xml.find("option/flag").attrib.update(eulerdamp="enable")
    xml.find("contact").clear()
    contact = xml.find("contact")
    world = xml.find("worldbody")
    ET.SubElement(world,"geom",name="floor",type="plane",size="0 0 .1",contype="0",conaffinity="0",rgba=".32 .34 .4 1")
    robot = {}
    for body in world.iter("body"):
        name = body.get("name")
        for k, geom in enumerate(list(body.findall("geom"))):
            mesh = geom.get("mesh","")
            if "rubber_hand" in mesh or (not case.head and mesh=="head_link") or geom.get("class")=="collision":
                body.remove(geom)
                continue
            if geom.get("class")=="foot":
                robot[geom.get("name")] = name
                continue
            if mesh and mesh in robot:
                body.remove(geom)
                continue
            key = mesh or name+f"_geom_{k}"
            robot[key] = name
            geom.set("name",key)
        if name.endswith("wrist_yaw_link"):
            side = name.split("_")[0]
            stem = side + "_stem"
            palm = side + "_palm"
            robot[stem] = robot[palm] = name
            ET.SubElement(body,"geom",name=stem,type="box",size=".02175 .022 .016",pos=".06325 0 0",mass="0",rgba=".3 .3 .34 1")
            if case.pads:
                # Nine individually compliant contacts seated on an actual
                # backing plate. Sphere centers follow a 0.72 m concavity.
                ET.SubElement(body,"geom",name=palm,type="box",size=".006 .055 .0425",pos=".080 0 0",mass="0",rgba=".09 .22 .30 1")
                for j,(y,z) in enumerate((y,z) for y in (-.038,0.,.038) for z in (-.027,0.,.027)):
                    key=f"{side}_pad_{j}"
                    robot[key]=name
                    radius=.016
                    x=.105-radius+(R+radius)-math.sqrt((R+radius)**2-y*y-z*z)
                    ET.SubElement(body,"geom",name=key,type="sphere",size=str(radius),
                                  pos=fmt((x,y,z)),mass="0",rgba=".09 .54 .59 1")
            else:
                ET.SubElement(body,"geom",name=palm,type="box",size=".01 .055 .0425",pos=".095 0 0",mass="0",rgba=".15 .41 .68 1")
        if name=="torso_link" and case.vest:
            # Optional visible foam guard. It overlaps the original shell.
            # The neck mount and the original trunk remain collision-active.
            robot['chest_pad']=name
            ET.SubElement(body,"geom",name="chest_pad",type="capsule",size=".043",
                          fromto=".088 -.045 .248 .088 .045 .248",mass="0",rgba=".09 .38 .42 1")
        if name=="torso_link" and case.backguard:
            # Explicit visible rear guard. The original trunk, rear cover and
            # neck mount are still active. Their mass properties are unchanged.
            robot['back_guard']=name
            ET.SubElement(body,"geom",name="back_guard",type="capsule",size=".055",
                          fromto="-.078 -.043 .225 -.078 .043 .225",mass="0",rgba=".10 .43 .44 1")
    body_ball = ET.SubElement(world,"body",name="ball",pos=f"1.5 0 {R}")
    ET.SubElement(body_ball,"freejoint",name="ball_joint")
    ET.SubElement(body_ball,"geom",name="ball",type="sphere",size=str(R),mass=str(case.mass),
                  contype="0",conaffinity="0",rgba=".69 .37 .19 1")
    if physics:
        def pair(a,b,mu,condim="3",fric=None,sol=".006 1"):
            ET.SubElement(contact,"pair",name=f"{a} + {b}",geom1=a,geom2=b,condim=condim,
                          friction=fric or fmt([mu,mu]),solref=sol,solimp=".94 .99 .0007")
        pair("ball","floor",MU_GROUND,"6",fmt([MU_GROUND,MU_GROUND,.005,.015,.015]))
        if brace_pair:
            name=brace_pair['geom']
            if name not in robot:raise ValueError(f'Unknown brace geometry {name}')
            pair(name,"ball",brace_pair.get('friction',MU_BRACE),sol=fmt(brace_pair['ref']))
            contact[-1].set("solimp",fmt(brace_pair['imp']))
            contact[-1].set("solreffriction",fmt(brace_pair["friction_ref"]))
        # Broadphase rejection avoids checking every high-resolution mesh against
        # the floor on every step. Foot boxes and ball-floor remain explicit pairs.
        floor = world.find("./geom[@name='floor']")
        floor.attrib.update(conaffinity="1",condim="3",friction=".45 .005 .0001",
                            solimp=".94 .99 .0007",solref=".006 1")
        ball = body_ball.find("geom")
        ball.attrib.update(conaffinity="2",condim="3",friction=fmt([MU_BRACE,.005,.0001]),
                           solimp=".94 .99 .0007",solref=".006 1")
        for geom in world.iter("geom"):
            name=geom.get("name")
            if name not in robot:continue
            ground_ok = not (name.endswith("_foot") or "ankle_" in name)
            friction = MU_HAND if name.endswith("_palm") or "_pad_" in name else MU_BRACE
            geom.attrib.update(contype="3" if ground_ok else "2",conaffinity="0",
                               condim="3",friction=fmt([friction,.005,.0001]),
                               solimp=".94 .99 .0007",solref=".006 1")
            if name.endswith("_foot"):
                pair(name,"floor",MU_FOOT)
            if "_pad_" in name:
                pair(name,"ball",MU_HAND,sol=".026 1")
                contact[-1].set("solimp",".60 .94 .0025")
        for side,op in [("left","right"),("right","left")]:
            for grp in ("palm","stem","wrist_yaw_link","wrist_pitch_link","wrist_roll_link","elbow_link"):
                for other in ("torso_link","pelvis","pelvis_contour_link",side+"_hip_roll_link",side+"_hip_yaw_link",
                              side+"_knee_link",op+"_hip_yaw_link",op+"_knee_link",op+"_palm"):
                    if not (side=="right" and grp=="palm" and other=="left_palm"):
                        pair(f"{side}_{grp}",other,.20)
        pair("left_foot","right_foot",.20)
    return ET.tostring(xml,encoding="unicode"),robot

def make(case,physics=True,dt=.002,brace_pair=None):
    xml,geoms=build(case,physics,dt,brace_pair=brace_pair)
    m=mj.MjModel.from_xml_string(xml)
    d=mj.MjData(m)
    assert m.nu==29 and m.nv==41 and m.nq==43
    assert np.allclose(m.actuator_trnid[:,0],np.arange(1,30))
    return m,d,geoms

def quat(r,p,y):
    half=.5*np.array([r,p,y])
    sr,sp,sy=np.sin(half)
    cr,cp,cy=np.cos(half)
    return np.array([cr*cp*cy+sr*sp*sy,sr*cp*cy-cr*sp*sy,cr*sp*cy+sr*cp*sy,cr*cp*sy-sr*sp*cy])

def matrix(q):
    A=np.empty(9)
    mj.mju_quat2Mat(A,np.asarray(q))
    return A.reshape(3,3)

def pose(q,ball):
    return np.r_[q[:3],quat(*q[3:6]),q[6:35],ball,1.,0.,0.,0.]

if __name__=="__main__":
    case=Case()
    m,d,g=make(case)
    print("body mass",m.body_subtreemass[1],"geom",len(g),"kp",m.actuator_gainprm[:,0])
    print("robot geoms",g.keys())
    q=np.zeros(35)
    q[:6]=[.32,0,.699,0,.46,0]
    q[6:12]=q[12:18]=[-.3,0,0,.5,-.66,0]
    q[20]=.20
    q[21:28]=[.3,.5,0,-.2,0,0,0]
    q[28:35]=[.3,-.5,0,-.2,0,0,0]
    d.qpos[:]=pose(q,[1.2,0,R])
    mj.mj_forward(m,d)
    print("CoM",d.subtree_com[1])
    for name in ["left_foot","left_ankle_roll_link","left_knee_link","torso_link","logo_link",
                 "left_shoulder_pitch_link","left_shoulder_roll_link","left_shoulder_yaw_link",
                 "left_elbow_link","left_palm"]:
        v=np.zeros(6)
        dist=mj.mj_geomDistance(m,d,m.geom(name).id,m.geom("ball").id,2,v)
        print(name,"pos",np.round(d.geom(name).xpos,3),"dist",round(dist,5),"near",np.round(v[:3],5))
    print("ankle normal",d.geom("left_foot").xmat.reshape(3,3)[:,2])
