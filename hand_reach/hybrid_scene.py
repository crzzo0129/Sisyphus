"""A fixed headless G1 with tiled palms and the original brace capsule.

The body inertias, all other collision hulls, servos and feet are preserved.
Both palm and chest contacts are enabled from reset until the run ends.
"""
from safety_grid import *
from ik import IK,palm_layout,pose
from wbc import rotation_from_y
from scipy.spatial.transform import Rotation

CHEST_R=.043
CHEST_HALF=.045
CHEST_POS=np.array([.088,0.,.248])

def hybrid_xml(sc,o,p=None):
    root=ET.fromstring(pad_xml(sc,o))
    torso=root.find(".//body[@name='torso_link']")
    torso.remove(torso.find("./geom[@name='shell_head_link']"))
    con=root.find("contact")
    for pair in list(con):
        if 'shell_head_link' in (pair.get('geom1'),pair.get('geom2')):con.remove(pair)
    ET.SubElement(torso,"geom",name="chest_pad",type="capsule",size=".043",
        fromto=".088 -.045 .248 .088 .045 .248",mass="0",rgba=".09 .38 .42 1",
        contype="8",conaffinity="3",condim="3",friction=".18 .005 .0001",
        solimp=".94 .99 .0007",solref=".018 1")
    bp=ET.SubElement(con,"pair",name="chest_ball",geom1="chest_pad",geom2="ball",
        condim="3",friction=".18 .18",solimp=".94 .99 .0007",solref=".018 1")
    if p is not None:
        bp.set("solref",f"{p.chest_tau} 1")
        bp.set("solimp",f"{p.chest_imp} {p.chest_max} {p.chest_depth}")
        if p.chest_friction_tau:bp.set("solreffriction",f"{p.chest_friction_tau} 1")
    for side in SIDES:
        for b in ('elbow_link','wrist_roll_link','wrist_pitch_link','wrist_yaw_link'):
            n="shell_"+side+"_"+b
            if root.find(".//geom[@name='"+n+"']") is not None:
                ET.SubElement(con,"pair",geom1="chest_pad",geom2=n,condim="3",friction=".18 .18")
        for n in [side+"_bracket"]+[side+"_pad_"+str(i) for i in range(o.count)]:
            ET.SubElement(con,"pair",geom1="chest_pad",geom2=n,condim="3",friction=".18 .18")
    return ET.tostring(root,encoding='unicode')

def hybrid(sc,o,p=None):
    return mj.MjModel.from_xml_string(hybrid_xml(sc,o,p))

def getcase():
    return baseline(OUT/'coupled_12_y8.json')

def capsule(m,d):
    j=m.body('torso_link').id
    R=d.xmat[j].reshape(3,3)
    c=d.xpos[j]+R@CHEST_POS
    y=R[:,1]@(d.qpos[36:39]-c)
    c+=R[:,1]*min(CHEST_HALF,max(-CHEST_HALF,y))
    db=c-d.qpos[36:39]
    dist=np.linalg.norm(db)
    n=db/dist
    return c-n*CHEST_R,n,dist-.72-CHEST_R

def chest_D(ik,ang=.39,waist=.27,pz=.691,R=.72,bpre=.00035):
    d=ik.d
    d.qpos[:3]=[0,0,pz]
    d.qpos[3:7]=pose(Rotation.from_euler('xyz',[0,ang,0]))
    d.qpos[19:22]=[0,0,waist]
    mj.mj_kinematics(ik.m,d)
    j=ik.m.body('torso_link').id
    c=d.xpos[j]+d.xmat[j].reshape(3,3)@CHEST_POS
    return c[0]+np.sqrt((R+CHEST_R)**2-(c[2]-R+bpre)**2)

def inspect():
    sc,g,k,o=getcase()
    m=hybrid(sc,o)
    ik=IK(m)
    np.set_printoptions(precision=3,suppress=True)
    print("Foot, arm joint bounds",m.jnt_range[[5]+list(range(16,23))])
    for ang,waist,pz in [(.39,.27,.691),(.46,.35,.68),(.52,.39,.675),(.58,.46,.66),(.6,.49,.645)]:
        D=chest_D(ik,ang,waist,pz)
        print("ang/waist,pz,D",ang,waist,pz,round(D,4))
        for py,hz in [(.153,.775),(.19,.7),(.24,.69),(.27,.675),(.30,.71),(.32,.76),(.35,.71)]:
            q,err=ik.init(x=.24,h=pz,ang=ang,waist=waist,bx=D,fy=.07,py=py,pz=hz,fstance=.04,xpre=.00025,bpre=.00035)
            d=ik.d
            bad=[(m.geom(c.geom1).name[:22],m.geom(c.geom2).name[:22],round(1000*c.dist,1)) for c in d.contact if c.dist<-.0006]
            p,n,gap=capsule(m,d)
            com=d.subtree_com[1]
            cop=[com[0]-np.tan(np.deg2rad(sc.slope))*com[2]]
            for mu in [0.,.18]:
                force=n+mu*np.array([n[2],0,-n[0]])
                ratio=force[0]*p[2]-force[2]*(p[0]-q[36])
                F=30.*9.81*np.sin(np.deg2rad(sc.slope))*.72/max(.1,-ratio)*force
                fz=m.body_subtreemass[1]*9.81*np.cos(np.deg2rad(sc.slope))
                cop.append((cop[0]*fz+F[0]*p[2]-F[2]*p[0])/(fz-F[2]))
            print(py,hz,'err%4.1f'%(err*1e3),q[22:29],'CoP',np.round(cop,3),'ank',q[[11,17]].round(2),bad[:3])
if __name__=='__main__':inspect()
