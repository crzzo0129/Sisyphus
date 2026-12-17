"""Pure sensor replay of kinematic actors, without constructing a simulator state.

Inputs are attitude (slope frame), angular velocity (body frame), 29 encoder
positions & rates, and the six shoulder torques last measured at the end of
each control interval. No scene, true robot translation, actual contact
forces or boulder state enters the act() interface. Planned stance loads and
time-indexed postures are reference signals supplied to the policy.
"""
from collections import deque
import numpy as np
import torch
from pathlib import Path
import argparse,json
from .evaluate import policy
from .model import Scene,build
from .motion import read
from .task import Task
from .leg_state import Legs

class Proprio:
    def __init__(self,path,fraction=.5):
        record,self.actor=policy(path)
        self.cfg=cfg=Task(**record['task'])
        if cfg.mode!='transfer' or cfg.inputs!='kinematic':
            raise ValueError('Expected a kinematic actor')
        # Use only the nominal robot model to obtain the fixed leg dimensions,
        # actuator limits and joint order. Never load a test scene.
        from dataclasses import replace
        m=build(replace(Scene(**record['scene']),course=None))
        self.robot=Legs(m,'cpu')
        self.kp=torch.tensor(m.actuator_gainprm[:,0],dtype=torch.float32)
        self.kd=torch.tensor(-m.actuator_biasprm[:,2],dtype=torch.float32)
        self.cap=torch.tensor(m.jnt_actfrcrange[1:30,1],dtype=torch.float32)
        self.lower=torch.tensor(m.actuator_ctrlrange[:,0],dtype=torch.float32)
        self.upper=torch.tensor(m.actuator_ctrlrange[:,1],dtype=torch.float32)
        self.scale=cfg.action_scale*torch.tensor([.55,.35,.31,.54,.34,.25]*2+[.32,.31,.31]+[.46,.4,.36,.50,.65,.76,.60]*2)
        self.ids=np.array([m.joint(side+'_shoulder_'+axis+'_joint').id-1 for side in ('left','right') for axis in ('pitch','roll','yaw')])
        self.limits=m.jnt_actfrcrange[self.ids+1,1].copy()
        self.records=[]
        self.deadline=None
        for name in filter(None,[cfg.motion,cfg.alternate]):
            src=read(name)
            ref={k:torch.as_tensor(src[k],dtype=torch.float32) for k in ('q','v','u','loads')}
            self.records.append(ref)
            self.frames=len(ref['q'])
        if cfg.alternate:
            primary,other=self.records
            first=min(int(x.min()) for k in primary if (x:=torch.where((primary[k]!=other[k]).any(1))[0]).numel())
            self.deadline=first-11-3
        self.relax=None
        if cfg.deck_weight:
            self.relax=[]
            for ref in self.records:
                f=ref['loads'][:,:2].sum(1)
                self.relax.append(int(torch.where(f>2.)[0][-1])+1)
        self.fraction=fraction
        self.size=round(2*cfg.period*50)
        for ref in self.records:
            q=ref.pop('q')
            # Discard all sphere pose and velocity references except commanded
            # forward speed, used in the original learned observation vector.
            ref['goal']=q[:,3:36].clone()
            ref['y']=q[:,1].clone()
            ref['speed']=ref.pop('v')[:,35].clone()
            ref['foot']=self.robot.fk(q[:,3:7],q[:,7:19])
        self.rest=self.records[0]['goal'][0,4:]
        self.reset()
    def reset(self):
        self.history=deque(maxlen=self.size)
        self.k=0
        self.prev=torch.zeros((1,29))
        self.branch=0
        self.gate=None
        self.delta=torch.zeros(3)
        self.error=torch.zeros((2,3))
        self.estimated=[]
        # Precompute the whole reference as in training. Vector and scalar
        # float32 pow kernels can disagree in the least significant bit.
        for ref in self.records:
            if self.cfg.lateral_power:
                weights=(ref['loads'][:,3:5].clamp(min=0.)/125.)**self.cfg.lateral_power
                ref['weights']=(weights+.004)/(weights.sum(1,keepdims=True)+.008)
    @torch.inference_mode()
    def act(self,attitude,omega,position,rate,prev_shoulder):
        k=self.k
        if k>=self.frames:raise ValueError('reference exhausted')
        def row(v,n):
            a=torch.as_tensor(v,dtype=torch.float32)
            if a.shape!=(n,):raise ValueError('sensor dimension')
            return a
        attitude=row(attitude,4)
        position=row(position,29)
        omega=row(omega,3)
        rate=row(rate,29)
        if self.deadline is not None and 0<k<=self.deadline:
            assert np.shape(prev_shoulder)==(6,)
            self.history.append(np.array(prev_shoulder,dtype=np.float64))
            if k==self.deadline:
                assert len(self.history)==self.size
                self.gate=float((np.sqrt(np.mean(np.square(self.history),0))/self.limits).max())
                self.branch=int(self.gate<self.fraction)
        ref=self.records[self.branch]
        goal=ref['goal']
        loads=ref['loads']
        r=goal[k]
        inc=torch.zeros(3)
        error=ref['foot'][k]-self.robot.fk(attitude[None],position[None,:12])[0]
        if not k:self.error=error
        if k:
            support=torch.minimum(loads[k-1,3:5],loads[k,3:5]).clamp(min=0.)
            w=(support+.5)/(support.sum()+1.)
            inc=((error-self.error)*w[:,None]).sum(0)
            step=inc.clone()
            if self.cfg.lateral_power:
                if 'weights' not in ref:
                    raise RuntimeError('Call reset after configuring lateral power')
                influence=ref['weights'][k-1]
                step[1]=((error-self.error)[:,1]*influence).sum()
            self.delta+=step
            self.delta[2]=(error[:,2]*w).sum()
            self.error=error
        self.estimated.append(self.delta.clone())
        j=min(k+4,self.frames-1)
        h=min(k+11,self.frames-1)
        tick=torch.zeros(7)
        tick[0]=k/(self.frames-1)
        tick[1]=4*(ref['y'][k]+self.delta[1])
        tick[2]=10*self.delta[2]
        tick[5]=3*ref['speed'][k]
        if self.relax is not None:
            mix=torch.as_tensor((k-self.relax[self.branch])/34.,dtype=torch.float32).clamp(0.,1.)
            tick[5]*=1.-mix
        features=torch.cat((tick,torch.zeros(3),7*(attitude-r[:4]),5*(position-r[4:]),
                            1.5*(r[4:]-self.rest),100.*inc,.7*omega,.25*rate,
                            torch.zeros(6),self.prev[0],5*(goal[j,4:]-r[4:]),3*(goal[h,4:]-r[4:]),
                            loads[k,:3]/75.,loads[j,:3]/75.,loads[k,3:5]/270.))
        raw=self.actor(features[None].clamp(-6.,6.))
        p=self.cfg
        self.prev=p.smooth*self.prev+(1-p.smooth)*raw.clamp(-1.8,1.8)
        command=p.prior*ref['u'][k]+(1-p.prior)*self.rest+self.prev[0]*self.scale
        if p.reserve:
            command=command.clamp(self.lower,self.upper)
            req=self.kp*(command-position)-self.kd*rate
            limit=self.cap*(1.-p.reserve)
            command+=(req.clamp(-limit,limit)-req)/self.kp
        self.k+=1
        return command.clamp(self.lower,self.upper).numpy().copy()

def verify(model,trajectory,pressure,lateral_power=None,reserve=None):
    torch.set_num_threads(1)
    z=np.load(trajectory)
    meta=json.loads(str(z['meta']))
    config=meta['rollout'].get('shoulder_gate')
    # Only the predeclared threshold is passed to an adaptive actor.
    # Never use the recorded branch as input to the selector.
    actor=Proprio(model,fraction=config['threshold'] if config else .5)
    if lateral_power is not None:actor.cfg.lateral_power=lateral_power
    if reserve is not None:actor.cfg.reserve=reserve
    actor.reset()
    if actor.cfg.alternate and not config:
        actor.branch=int(meta['task']['branch'])
        actor.deadline=None
    a=np.load(pressure)
    q=z['qpos'][::10]
    v=z['qvel'][::10]
    tau=a['torque'][9::10,actor.ids]
    ctrl=z['ctrl']
    assert len(q)==len(v)==len(tau) and ctrl.shape==(len(q)*10,29)
    # Construct the exact reduced sensor record before computing any command.
    sensor=np.column_stack((q[:,3:7],v[:,3:6],q[:,7:36],v[:,6:35],np.vstack([np.zeros(6),tau[:-1]])))
    assert sensor.shape==(len(q),71)
    u=np.stack([actor.act(r[:4],r[4:7],r[7:36],r[36:65],r[65:]) for r in sensor])
    err=np.max(abs(ctrl-np.repeat(u,10,axis=0)),axis=1)
    expected=config
    if expected:
        assert actor.branch==expected['branch'] and abs(actor.gate-expected['max_fraction'])<1.e-8
    ref=read(actor.cfg.alternate if actor.branch else actor.cfg.motion)
    # The auditor alone can read true locations, after all actions are fixed.
    delta=torch.stack(actor.estimated).numpy()
    drift=np.array(ref['q'])[:len(q),1]+delta[:,1]-q[:,1]
    report=dict(ticks=len(q),physics_steps=len(ctrl),sensor_shape=list(sensor.shape),
                threshold=actor.fraction if config else None,branch=actor.branch,ratio=actor.gate,peak_ctrl_error=float(err.max()),
                differing_steps=int((err>0).sum()),peak_lateral_error_mm=float(abs(drift).max()*1000.),
                end_lateral_error_mm=float(drift[-1]*1000.))
    print(report,flush=True)
    if err.max()>1.e-6:raise ValueError('command mismatch')
    Path(trajectory).with_suffix('.sensors.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('trajectory')
    ap.add_argument('pressure')
    ap.add_argument('--lateral-power',type=int,choices=range(5))
    ap.add_argument('--reserve',type=float)
    opt=ap.parse_args()
    verify(opt.model,opt.trajectory,opt.pressure,opt.lateral_power,opt.reserve)
