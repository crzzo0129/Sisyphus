"""One fixed world with real 12°→15° terrain, hand and chest contacts.

The approach controller is gait_seed's fixed-gravity ramp tracker. After
both feet pass the transition, the terminal plane provides an inertial basis
for the hand/chest transfer QP. Transforming observations into this basis
never changes the state of the simulated robot or its sphere.
"""
from pathlib import Path
import os,sys
sys.dont_write_bytecode=True
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'gait_seed'))
import ramp,terrain
from bridge import *
from bridge_seed import export
from replay_transfer import load_recipe
from collections import deque

ROOT_OUT=HERE/'outputs'/'transfer'
def world_xml(sc,o,p,surface):
    root=ET.fromstring(hybrid_xml(sc,o,p))
    terrain_xml=ET.fromstring(terrain.ramp_xml(sc,surface))
    labels=set(terrain.floor_names(surface))
    w=root.find('worldbody')
    w.remove(w.find("./geom[@name='floor']"))
    for geom in terrain_xml.find('worldbody').findall('geom'):
        if geom.get('name') in labels:w.append(geom)
    con=root.find('contact')
    for node in list(con):
        if 'floor' in (node.get('geom1'),node.get('geom2')):con.remove(node)
    for node in terrain_xml.find('contact'):
        if node.get('geom1') in labels or node.get('geom2') in labels:con.append(node)
    return ET.tostring(root,encoding='unicode')

def ramp_case():
    plan=ramp.RampPlan(tile9=True,arm_ratio=.94,guard_ankle=24.,final_follow=.85,
                    final_lateral_weight=3.3,mu_diag=.58,yaw_mix=12.,final_yaw_mix=10.,
                    cycles=48,hold_s=2.5)
    return plan,terrain.Grade(kind='planes',chords=16)

def setup(plan=None,grade=None,p=None,config=None):
    if config is None:
        (sc,_,_,o),x=load_recipe('hand_chest_12')
    else:sc,o,x=config
    plan=plan or ramp_case()[0]
    grade=grade or ramp_case()[1]
    p=p or x
    sc=replace(sc,slope=grade.initial_deg)
    xml=world_xml(sc,o,p,terrain.Surface(grade))
    m=mj.MjModel.from_xml_string(xml)
    r=ramp.Runner(plan,grade,scene=sc,physics=m)
    return r,xml,o,p

class LoadEstimator:
    """Causal averaging over the previous contact history, never ahead."""
    def __init__(self,r):
        self.r=r
        self.m=m=r.m
        self.dt=r.scene.dt
        self.floor={m.geom(s).id:i for i,s in enumerate(terrain.floor_names(r.surface))}
        self.foot={m.geom(s+'_foot').id for s in SIDES}
        self.ball=m.geom('ball').id
        self.hands={m.geom(f'{s}_pad_{i}').id for s in SIDES for i in range(9)}
        self.torso=m.geom('chest_pad').id
        self.cf=np.zeros(6)
        self.history=deque(maxlen=round(2*r.ref.a.step_t/self.dt))
        self.last=np.zeros(6)

    def measure(self,d,ball_center):
        m=self.m
        cf=self.cf
        force=np.zeros(3);moment=0.
        leg_grade=ball_grade=0.;legs=floor=0.
        for j,c in enumerate(d.contact):
            a,b=c.geom1,c.geom2
            fg=a if a in self.floor else (b if b in self.floor else None)
            if fg is not None:
                obj=b if fg==a else a
                if obj not in self.foot and obj!=self.ball:continue
                mj.mj_contactForce(m,d,j,cf)
                tangent=self.r.surface.angles[self.floor[fg]]
                if obj in self.foot:leg_grade+=cf[0]*tangent;legs+=cf[0]
                else:ball_grade+=cf[0]*tangent;floor+=cf[0]
            elif a==self.ball or b==self.ball:
                obj=b if a==self.ball else a
                if obj not in self.hands and obj!=self.torso:continue
                mj.mj_contactForce(m,d,j,cf)
                sign=1. if b==self.ball else -1.
                F=(sign*cf[:3])@c.frame.reshape(3,3)
                force+=F
                moment+=(c.pos[2]-ball_center[2])*F[0]-(c.pos[0]-ball_center[0])*F[2]
        alpha=leg_grade/max(1e-10,legs)
        beta=ball_grade/max(1e-10,floor)
        push=force[0]*math.cos(beta)+force[2]*math.sin(beta)+moment/self.r.scene.R
        self.history.append((push,math.degrees(alpha)))
        if len(self.history)==self.history.maxlen:
            avg=np.mean(np.asarray(self.history),axis=0)
        else:avg=[0.,0.]
        self.last=np.array([push,avg[0],self.r.grade.initial_deg+math.degrees(alpha),
            self.r.grade.initial_deg+avg[1],self.r.grade.initial_deg+math.degrees(beta),legs])
        return self.last

def cook_grade():
    r,xml,o,p=setup()
    m,d,dt=r.m,r.d,r.scene.dt
    flow=LoadEstimator(r)
    print('Relevant upper-end gait',r.ref.b,'gains',r.k1,flush=True)
    clocks=[];states=[];est=[];notes=[]
    bad=Counter()
    for j in range(round(28./dt)+1):
        t=dt*j
        if j%100==0 and t>=23.:
            clocks.append(t);states.append(export(m,d));est.append(flow.last)
        mj.mj_forward(m,d)
        d.ctrl[:]=r.action(t)
        b=d.qpos[36:39].copy()
        mj.mj_step(m,d)
        n=forces(m,d,r.labels,bad)
        measurement=flow.measure(d,b)
        if j%25==0:notes.append([t,r.ref.s,*measurement,*n,d.qpos[37]])
        if j%500==0 or (t>=23. and j%100==0):
            print('t%5.2f s%.3f y%+.3f est %.1fN sole%.2f ball%.2f F%.0f bad%.0f'%(
                t,r.ref.s,d.qpos[37],measurement[1],measurement[3],measurement[4],n[:2].sum(),n[6]),flush=True)
        if r.ref.local(d.qpos[:3])[2]<.54 or n[6]>1.:break
    print('other contacts',bad)
    np.savez_compressed(ROOT_OUT/'grade_seed_tmp.npz',times=clocks,states=states,avg=est,notes=notes)
if __name__=='__main__':cook_grade()
