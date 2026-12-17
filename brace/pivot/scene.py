"""Common, unchanged G1, ball and slope for in-place load-transfer experiments."""
from pathlib import Path
import os,sys
for k in ('OMP_NUM_THREADS','OMP_THREAD_LIMIT','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent))
from model import *
from surface import mesh_query,mesh_source,tris
from audit import self_clearance
import json,csv
from dataclasses import asdict,replace
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline,CubicHermiteSpline,PchipInterpolator
from time import perf_counter

OUT=BASE/'outputs'
OUT.mkdir(exist_ok=True)
@dataclass(frozen=True)
class Task:
    slope:float=10.
    mass:float=20.
    dt:float=.002
    tick:float=.02
    mu:float=.18
    hand_mu:float=.28
    slip_ref:float=0.
    contact_ref:float=.012
    impedance:tuple=(.50,.94,.003)
    ratio:float=10.
    shield:bool=True
    shoulder:bool=False
    guard_x:float=.0
    guard_y:float=.159
    guard_z:float=.225
    guard_radius:float=.051
    guard_mount:str='torso_link'
    width:float=.112
    foot_yaw:float=67.5
    stagger:float=0.
    toe_out:float=0.
    closure:float=.0006
    ball_tau:float=.006
    ball_impedance:tuple=(.94,.99,.0007)

def mat(r,p,y):
    return matrix(quat(r,p,y))

def toquat(A):
    z=np.empty(4)
    mj.mju_mat2Quat(z,np.asarray(A,order='C').reshape(-1))
    return z

def rotvec(A):
    return Rotation.from_matrix(A).as_rotvec()

def feet(task):
    a=np.radians(task.foot_yaw)
    B=mat(0.,0.,a)
    p=np.array([[.5*task.stagger,task.width,0.],[-.5*task.stagger,-task.width,0.]])@B.T
    Rf=np.array([mat(0.,0.,a+np.radians(k*task.toe_out)) for k in (1.,-1.)])
    return p,Rf

def build_turn(task,physics=True):
    case=Case('chest',task.slope,task.mass,False,True,True,task.shield)
    xml,robot=build(case,physics,task.dt)
    tree=ET.fromstring(xml)
    tree.find('option').set('impratio',str(task.ratio))
    if task.shoulder:
        # A single visible anatomic bumper over each lateral deltoid.
        for side,sg in [('left',1.),('right',-1.)]:
            link='torso_link' if task.guard_mount=='torso_link' else side+'_'+task.guard_mount
            body=tree.find(".//body[@name='"+link+"']")
            key=side+'_guard'
            robot[key]=link
            ET.SubElement(body,'geom',name=key,type='sphere',pos=fmt([task.guard_x,task.guard_y*sg,task.guard_z]),
                size=fmt([task.guard_radius]),mass='0',contype='3' if physics else '0',conaffinity='0',rgba='.10 .44 .47 1')
    if physics:
        contact=tree.find('contact')
        for geom in tree.iter('geom'):
            name=geom.get('name')
            if name not in robot and name!='ball':continue
            if name.endswith('_foot') or '_pad_' in name:continue
            mu=task.hand_mu if name.endswith('_palm') else task.mu
            geom.set('friction',fmt([mu,.005,.0001]))
            geom.set('solref','.012 1')
            geom.set('solimp','.50 .94 .003')
        for pair in contact.iter('pair'):
            if pair.get('name')=='ball + floor':
                pair.set('solref',fmt([task.ball_tau,1.]))
                pair.set('solimp',fmt(task.ball_impedance))
            if '_pad_' in pair.get('name',''):
                pair.set('friction',fmt([task.hand_mu,task.hand_mu]))
        if task.slip_ref>0:
            shells=('chest_pad','back_guard','right_guard','left_guard','right_shoulder_roll_link','left_shoulder_roll_link')
            for k in shells:
                if k not in robot:continue
                ET.SubElement(contact,'pair',name=k+' + ball',geom1=k,geom2='ball',condim='3',
                    solref=fmt([task.contact_ref,1.]),solreffriction=fmt([task.slip_ref,1.]),
                    solimp=fmt(task.impedance),friction=fmt([task.mu,task.mu]))
    return ET.tostring(tree,encoding='unicode'),robot
def make_turn(task,physics=True):
    string,geoms=build_turn(task,physics)
    m=mj.MjModel.from_xml_string(string);d=mj.MjData(m)
    return m,d,geoms

def dump(path,value):
    def encode(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        raise TypeError(type(v))
    path.write_text(json.dumps(value,default=encode,ensure_ascii=False,indent=2),encoding='utf8')

class Scene:
    def __init__(self,task=Task(),physics=False):
        self.task=task
        self.m,self.d,self.geoms=make_turn(task,physics)
        m=self.m
        self.ball=m.geom('ball').id
        self.floor=m.geom('floor').id
        self.torso=m.body('torso_link').id
        self.base=m.body('pelvis').id
        self.soles=np.array([m.geom(s+'_foot').id for s in ('left','right')])
        self.hands=[[m.geom(f'{s}_pad_{j}').id for j in range(9)] for s in ('left','right')]
        self.names=[m.geom(i).name for i in range(m.ngeom)]
        self.lo,self.hi=m.jnt_range[1:30].T
        self.kp=m.actuator_gainprm[:,0]
        self.limits=m.jnt_actfrcrange[1:30,1]
        self.jp=np.empty((3,41));self.jr=np.empty_like(self.jp)
        self.cf=np.empty(6)
        self.sole_target,self.foot_orientation=feet(task)
    def forward(self,q,v=None):
        m,d=self.m,self.d
        d.qpos[:]=q
        if v is not None:d.qvel[:]=v
        mj.mj_fwdPosition(m,d)
        if v is not None:mj.mj_fwdVelocity(m,d)
        return d
    def sole(self):
        C=self.d.geom_xmat[self.soles].reshape(2,3,3)
        return self.d.geom_xpos[self.soles]-.008*C[:,:,2],C
    def gap(self,key,dist=.25):
        if isinstance(key,str):key=self.m.geom(key).id
        return mj.mj_geomDistance(self.m,self.d,key,self.ball,dist,None)
    def closest(self,idx):
        if isinstance(idx,str):idx=self.m.geom(idx).id
        gap=mj.mj_geomDistance(self.m,self.d,idx,self.ball,3.,self.cf)
        p=self.cf[:3].copy()
        return gap,p,(self.d.qpos[36:39]-p)/(R+gap)
    def front(self):
        d=self.d
        T=d.xmat[self.torso].reshape(3,3)
        return math.atan2(T[1,0],T[0,0]),T
    def stance(self,yaw=0.,pelvis=None,pitch=.12,ball=1.10):
        p=self.task
        if pelvis is None:pelvis=np.radians(p.foot_yaw)
        q=self.m.qpos0.copy()
        q[:3]=[.14,0.,.703]
        q[3:7]=toquat(mat(0.,pitch,0.)@mat(0.,0.,pelvis))
        q[7:19]=np.array([-.35,.075,0.,.64,-.29,-.06,-.35,-.075,0.,.64,-.29,.06])
        q[19:22]=[yaw-pelvis,0.,.08]
        arm=np.array([.15,.25,-.30,.84,.65,.05,.12])
        q[22:29]=arm
        q[29:36]=arm*[1.,-1.,-1.,1.,-1.,1.,-1.]
        q[36:39]=[ball,0.,R]
        return q
