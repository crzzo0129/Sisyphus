"""Full-body training tasks with a free, unactuated sphere.

Coordinates in observations are in the local slope frame. They include privileged
kinematics of the ball. No claim is made that the resulting actor is a blind policy.
"""
import json, math
from dataclasses import dataclass
from pathlib import Path
import torch
import numpy as np

@dataclass
class Task:
    mode: str='hands'
    speed: float=.27
    period: float=.88
    horizon: int=600
    prior: float=1.
    action_scale: float=1.
    smooth: float=.35
    noise: float=.004
    moving_init: float=.55
    style: float=1.
    gait: float=1.
    term: float=5.
    start_phase: float=0.
    load_weight: float=0.
    slip_weight: float=0.
    motion: str=''
    drive: float=1.
    min_speed: float=0.
    risk: float=0.
    release: float=0.
    contact_slip: float=0.
    pacing: float=0.
    inputs: str='full'
    alternate: str=''
    branch: int=0
    assurance: float=0.
    deck_weight: float=0.
    lateral_power: int=0
    reserve: float=0.
    reset_jitter: float=0.
    mobility: float=0.
    landing: float=0.
    touchdown: float=0.
    handover: float=0.
    exchange: float=0.
    contact_window: int=0
    burden: float=0.
    balance_gain: float=0.
    servo_gain: float=0.

def norm2(x): return torch.sum(x*x,dim=-1)
def e2(x): return torch.mean(x*x,dim=-1)

def make_task(eng,sc,cfg):
    if cfg.mode=='transfer':
        from .sequence import Transfer
        return Transfer(eng,sc,cfg)
    return Push(eng,sc,cfg)

class Push:
    def __init__(self,eng,sc,cfg):
        self.eng=eng
        self.sc=sc
        self.cfg=cfg
        self.m=eng.m
        self.n=n=eng.n
        self.device=dev=eng.device
        self.mode=cfg.mode
        self.hand=cfg.mode in ('hands','both','free')
        self.back=cfg.mode=='back'
        self.brace=not self.hand
        self.arr=lambda a:torch.as_tensor(a,device=dev,dtype=torch.float32)
        self.ids=lambda a:torch.as_tensor(a,device=dev,dtype=torch.long)
        self.horizon=cfg.horizon
        ref=json.loads(Path(__file__).with_name('reference.json').read_text())
        if cfg.motion:
            from .motion import read
            ref=read(cfg.motion)
            assert ref['meta']['mode']==cfg.mode
        q=np.array(ref['q'])
        u=np.array(ref['u'])
        v=np.array(ref['v'])
        palm=np.array(ref['palm'])
        fw=np.array(ref['foot'])
        hw=np.array(ref['hand'])
        if cfg.mode=='both':
            # Time-shift the second hand so both remain at mid contact.
            for j in (0,1):
                arm=slice(15+7*j,22+7*j)
                off=11+22*j
                q[:,7+arm.start:7+arm.stop]=q[off,7+arm.start:7+arm.stop]
                u[:,arm]=u[off,arm]*.45+q[off,7+arm.start:7+arm.stop]*.55
                palm[:,j]=palm[off,j]
            hw[:]=.5
            v[:,21:35]=0.
        if self.brace and not cfg.motion:
            tag=f"{cfg.mode}_{int(sc.head)}h_{int(sc.slope)}deg_{int(sc.mass)}kg"
            info=ref['braces'][tag]
            self.assisted=info['assisted']
            qb=np.array(info['q'])
            ub=np.array(info['u'])
            cyclic=q[:,7:19]-q[:,7:19].mean(axis=0)
            q[:]=qb
            u[:]=ub
            v[:]=0.
            # A weak symmetric timing hint on top of static equilibrium targets.
            a=.25 if not self.back else .14
            u[:,:12]+=a*cyclic
            hw[:]=0.
        if self.brace:
            self.contact_gid=self.m.geom({'chest':'chest_pad' if sc.vest else 'guard_sternum','shoulder':'left_shoulder_tip','back':'guard_chest'}[cfg.mode]).id
            self.contact_radius=self.m.geom_size[self.contact_gid,0]
        self.frames=len(q)
        self.refq=self.arr(q)
        self.refv=self.arr(v)
        self.refu=self.arr(u)
        self.fw=self.arr(fw)
        self.hw=self.arr(hw)
        self.palm=self.arr(palm)
        self.arc_swing=((self.palm.norm(dim=-1)-sc.radius)/.03).clamp(0.,1.)
        self.rest=self.refq[0,7:36].clone()
        self.initq=self.refq[0:1]
        self.loopsteps=max(10,round(cfg.period/.02))
        self.nominal_load=sc.mass*9.81*(math.sin(math.radians(sc.slope))+sc.rolling/sc.radius)
        self.act_scale=cfg.action_scale*self.arr([.54,.36,.32,.56,.45,.26]*2+[.30,.30,.30]+[.45,.38,.35,.44,.60,.75,.60]*2)
        self.lower=self.arr(self.m.actuator_ctrlrange[:,0])
        self.upper=self.arr(self.m.actuator_ctrlrange[:,1])
        self.limits=self.arr(self.m.jnt_actfrcrange[self.m.actuator_trnid[:,0],1])
        self.joint_low=self.arr(self.m.jnt_range[1:30,0])
        self.joint_high=self.arr(self.m.jnt_range[1:30,1])
        self.footid=[self.m.geom(s+'_foot').id for s in ('left','right')]
        self.wrist=[self.m.body(s+'_wrist_yaw_link').id for s in ('left','right')]
        self.torso=self.m.body('torso_link').id
        self.legids=[self.m.geom(s+'_thigh').id for s in ('left','right')]
        self.knees=[self.m.geom(s+'_shin').id for s in ('left','right')]
        self.idx_grid=self.ids(np.arange(n))
        self.cnt=torch.zeros(n,device=dev,dtype=torch.long)
        self.phase=self.cnt.clone()
        self.prev=torch.zeros((n,29),device=dev)
        self.distance=torch.zeros(n,device=dev)
        self.start=self.distance.clone()
        self.yaw0=self.distance.clone()
        self.velocity_ema=self.distance.clone()
        self.roll=self.distance.clone()
        self.maxpos=self.distance.clone()
        self.returns=self.distance.clone()
        self.next_mask=torch.ones(n,dtype=torch.bool,device=dev)
        self.reset_all()
        self.obs_dim=self.observe().shape[1]
        self.metrics=['reward','length','progress','vball','vbody','pitch','min_gap','foot_z','lateral','action','end']
    def frame(self):
        return (self.phase*self.frames)//self.loopsteps
    def reset_all(self,deterministic=False,shift=0.):
        self.reset(torch.ones(self.n,device=self.device,dtype=torch.bool),deterministic,shift)
    def reset(self,done,deterministic=False,shift=0.):
        # No physics engine reset is needed for a fixed topology with no actuators
        # carrying internal state. Explicitly clear constraint warm starts on reset.
        e=self.eng
        if deterministic:
            iphase=torch.full_like(self.phase,int(round(self.cfg.start_phase*self.loopsteps))%self.loopsteps)
            moving=torch.zeros_like(self.cnt,dtype=torch.bool)
        else:
            moving=torch.rand(self.n,device=self.device)<self.cfg.moving_init
            rand=torch.randint(self.loopsteps,(self.n,),device=self.device)
            fixed=(rand%2)*(self.loopsteps//2)
            iphase=torch.where(moving,rand,fixed)
        self.phase=torch.where(done,iphase,self.phase)
        ii=self.frame()
        q=self.refq[ii].clone()
        v=torch.where(moving[:,None],self.refv[ii],0.)
        if not deterministic and self.cfg.noise:
            noise=(torch.rand((self.n,4),device=self.device)-.5)*2*self.cfg.noise
            q[:,36]+=noise[:,0].abs()
            q[:,37]+=noise[:,1]
            v[:,0]+=noise[:,2]*5
            v[:,1]+=noise[:,3]*4
        else:
            q[:,37]+=shift
        for field,new in ((e.qpos,q),(e.qvel,v),(e.qacc_warmstart,torch.zeros_like(v))):
            field.copy_(torch.where(done[:,None],new,field))
        e.time.copy_(torch.where(done,0.,e.time))
        self.prev=torch.where(done[:,None],0.,self.prev)
        self.cnt=torch.where(done,0,self.cnt)
        self.start=torch.where(done,q[:,36],self.start)
        self.maxpos=torch.where(done,q[:,36],self.maxpos)
        self.velocity_ema=torch.where(done,v[:,35],self.velocity_ema)
        self.returns=torch.where(done,0.,self.returns)
    def observe(self,qobs=None,vobs=None):
        e=self.eng
        q=(e.qpos if qobs is None else qobs).float()
        v=(e.qvel if vobs is None else vobs).float()
        idx=self.frame()
        ph=(2.*math.pi/self.loopsteps)*self.phase.float()
        delta=q[:,36:39]-q[:,:3]
        prior=self.refq[idx]
        # Translation invariant. Observations include 29 joint errors to a constant
        # nominal posture, previous bounded actions and both root and stone velocities.
        ft=torch.stack((ph.sin(),ph.cos(),2*ph.sin()*ph.cos(),
                        q[:,1]*4.,(q[:,2]-self.initq[0,2])*10.,
                        (delta[:,0]-self.initq[0,36])*6.,delta[:,1]*7.,delta[:,2]*6.,
                        self.velocity_ema*2.,(self.cnt.float()/14).clamp(max=1.)),dim=1)
        obs=torch.cat((ft,(q[:,3:7]-self.initq[:,3:7])*6.,
                       (q[:,7:36]-self.rest)*2.5,v[:,:3]*2.,v[:,3:6]*.6,
                       v[:,6:35]*.18,v[:,35:38]*2.,v[:,38:41]*1.2,
                       self.prev, (q[:,7:36]-prior[:,7:36])*2.5*self.cfg.prior),dim=1)
        return torch.nan_to_num(obs).clamp_(-6.,6.)
    def apply(self,raw):
        idx=self.frame()
        bounded=raw.clamp(-1.7,1.7)
        filtered=self.cfg.smooth*self.prev+(1.-self.cfg.smooth)*bounded
        self.delta_action=filtered-self.prev
        self.prev=filtered
        base=self.cfg.prior*self.refu[idx]+(1.-self.cfg.prior)*self.rest[None,:]
        self.eng.ctrl.copy_((base+filtered*self.act_scale).clamp(self.lower,self.upper))
        self.eng.step()
    def load_reward(self,i):
        # Reads all solved substeps; aggregation preserves the distinction between
        # distributed pressure in space and a single point sweeping over the palm.
        cfg=self.cfg
        force=self.eng.gauge.force.clip(0.,2000.)
        normal=force[:,:,:18].reshape(self.n,-1,2,3,3)
        total=normal.sum((-2,-1))
        weight=normal/total[:,:,:,None,None].clamp(min=1.)
        share=total/total.sum(2,keepdim=True).clamp(min=2.)
        load=total.sum(2)
        peak=load.max(1).values
        minload=load.min(1).values
        unplanned=force[:,:,18]+force[:,:,21]
        target=self.nominal_load
        if self.hand:
            # Lower bound on the minor eigenvalue of the 2D footprint in grid
            # coordinates. A collinear distribution yields zero regardless of count.
            row=weight.sum(-1)
            col=weight.sum(-2)
            y=row[...,2]-row[...,0]
            z=col[...,2]-col[...,0]
            yy=row[...,2]+row[...,0]-y*y
            zz=col[...,2]+col[...,0]-z*z
            yz=weight[...,0,0]+weight[...,2,2]-weight[...,0,2]-weight[...,2,0]-y*z
            minor=.5*(yy+zz-((yy-zz).square()+4.*yz.square()).clamp(min=0.).sqrt())
            footprint=(minor/.19).clamp(0.,1.)*.48+.52*(1.-(weight.square().sum((-1,-2))-.11)/.89).clamp(0.,1.)
            centered=torch.exp(-1.85*(y*y+z*z))
            quality=1.2*footprint+.45*centered
            reward=((share*quality).sum(2)*(load/(.52*target)).clamp(max=1.)).mean(1)
            expected=self.hw[i]
            phase_match=1.-(share.mean(1)-expected).abs().sum(1)*.5
            reward+=.68*phase_match
            reward+=.42*(minload/(.41*target)).clamp(max=1.)
            reward-=.81*((peak/target-2.05).clamp(0.,3.)**2)
            unplanned=force[:,:,18:22].sum(-1)
        else:
            idx=20 if self.mode=='shoulder' else 19
            force_on_target=force[:,:,idx]
            reward=1.65*(force_on_target/(target*.75)).clamp(max=1.).mean(1)
            reward+=.62*(force_on_target.min(1).values/(target*.33)).clamp(max=1.)
            reward-=.48*((force_on_target.max(1).values/target-2.35).clamp(0.,3.)**2)
        if cfg.contact_slip:
            foot_speed=force[:,:,24:26].sum((1,2))/force[:,:,22:24].sum((1,2)).clamp(min=50.)
            cost=foot_speed.clamp(max=.35)
            if self.hand:
                hand_speed=force[:,:,26].sum(1)/load.sum(1).clamp(min=15.)
                cost=cost+.4*hand_speed.clamp(max=.30)
            reward-=cfg.contact_slip*cost
        reward-=1.5*(unplanned.mean(1)/target).clamp(max=2.)
        return reward
    def step(self,raw,reset=True):
        if self.cfg.slip_weight>0:
            last_feet=self.eng.geom_xpos[:,self.footid].float().clone()
        self.apply(raw)
        cfg=self.cfg
        n=self.n
        e=self.eng
        q=e.qpos.float()
        v=e.qvel.float()
        pos=e.xpos
        i=self.frame()
        self.cnt+=1
        self.phase=(self.phase+1)%self.loopsteps
        target=self.refq[self.frame()]
        body=q[:,:3]
        ball=q[:,36:39]
        rel=ball-body
        wrist=pos[:,self.wrist].float()
        if e.cuda:
            # MuJoCo Warp stores Cartesian orientations in wxyz quaternions.
            w,x,y,z=e.xquat[:,self.torso].unbind(-1)
            upper_z=1-2*(x*x+y*y)
            upper_x=2*(x*z+w*y)
            w,x,y,z=e.xquat[:,self.wrist].unbind(-1)
            axis=torch.stack((1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)),dim=-1)
        else:
            rb=e.xmat[:,self.torso].float()
            upper_z,upper_x=rb[:,2,2],rb[:,0,2]
            axis=e.xmat[:,self.wrist,:,0].float()
        pads=wrist+.105*axis
        pr=ball[:,None,:]-pads
        dist=pr.norm(dim=2)
        gap=dist-self.sc.radius
        normal=((pr*axis).sum(-1)/dist.clamp(min=.01)).clamp(-1.,1.)
        bp=v[:,35]
        vx=v[:,0]
        self.velocity_ema=.88*self.velocity_ema+.12*bp
        progress=ball[:,0]-self.start
        self.maxpos=torch.maximum(self.maxpos,ball[:,0])
        rollback=self.maxpos-ball[:,0]
        torso_pitch=torch.atan2(upper_x,upper_z)
        foot=e.geom_xpos[:,self.footid].float()
        fz=(foot[:,:,2]-.008).clamp(min=0.)
        anchor=self.initq[0]
        target_gap=anchor[36]-anchor[0]
        dv=self.velocity_ema-cfg.speed
        track=torch.exp(-10*dv.square())
        follow=torch.exp(-5*(vx-cfg.speed).square())
        center=torch.exp(-32.*rel[:,1].square()-7.*body[:,1].square())
        matchgap=torch.exp(-100*(rel[:,0]-target_gap).square())
        # Upright relative to the desired load-bearing lean, with room for adaptation.
        rorient=torch.exp(-25*norm2(q[:,3:7]-target[:,3:7]))
        height=torch.exp(-130.*(q[:,2]-anchor[2]).square())
        contact=torch.exp(-75.*gap.abs())*torch.exp(-12*(1-normal))
        palm_mean=contact.mean(1)
        intent=self.fw[i]
        swing=(1.-intent)*(1.-intent)
        foot_h=(fz-.028*swing).square()
        feet_r=torch.exp(-1700.*foot_h).mean(1)
        # Do not pay twice for momentum after letting go of the stone.
        connected=torch.exp(-28.*(rel[:,0]-target_gap-.05).clamp(min=0.))
        alive=1.1*height+.8*rorient+.55*center+.55*matchgap
        motion=cfg.drive*connected*(1.5*track+1.1*follow+1.8*bp.clamp(-.35,.65)+2.2*vx.clamp(-.35,.65))
        if cfg.pacing:
            # Above command speed a full body push should stop accelerating.
            motion+=cfg.pacing*(1.6*torch.exp(-48.*dv.square())+
                       .9*torch.exp(-22.*(vx-cfg.speed).square())-
                       2.1*(dv.clamp(-.35,.45).abs()+(vx-cfg.speed).abs().clamp(max=.45)))
        posture=e2(q[:,7:22]-target[:,7:22])
        body_ref=torch.exp(-18.*posture)
        gait=cfg.gait*(.6*feet_r+.45*body_ref)
        if self.hand:
            # Transfer involves pressing with one aligned palm and returning the other.
            wt=self.hw[i]
            pressure=(wt*contact).sum(1)
            path_err=norm2(pr+self.palm[i])
            hand_track=torch.exp(-240.*path_err).mean(1)
            align=torch.exp(-10*(1.-normal)).mean(1)
            style=cfg.style*(.7*align+.7*hand_track+.9*pressure+.55*palm_mean)
            style+=.3*torch.exp(-3.*e2(q[:,22:36]-target[:,22:36]))
            # Protect the upper-body task against falling onto the stone.
            style-=.45*(.96-rel[:,0]).clamp(min=0)*15.
            if cfg.release:
                # Require a genuine airborne recovery phase. A pure left/right
                # shift of pressure with both pads brushing the stone is weaker.
                swing=self.arc_swing[i]
                gap_target=.040*swing
                free=1.-wt
                lift=(free*torch.exp(-1800.*(gap-gap_target).square())).sum(-1)
                enough=(swing*((gap-.002)*28.).clamp(0.,1.)).sum(-1)
                match=(wt*torch.exp(-200.*gap.abs())).sum(-1)
                style+=cfg.release*(1.2*lift+1.5*enough+.45*match)
                style-=.48*(free*contact).sum(-1)
        else:
            surface=e.geom_xpos[:,self.contact_gid].float()
            dg=(ball-surface).norm(dim=-1)-self.sc.radius-self.contact_radius
            target_tilt=target[:,5] if not self.back else target[:,4]
            dist_r=torch.exp(-40*dg.abs())
            style=cfg.style*(1.15*dist_r+.45*matchgap+.35*torch.exp(-4.*e2(q[:,22:36]-target[:,22:36])))
            if self.mode!="back": style+=.6*palm_mean
        if cfg.load_weight: style+=cfg.load_weight*self.load_reward(i)
        if cfg.slip_weight:
            df=(foot[:,:,:2]-last_feet[:,:,:2]).norm(dim=2)/.02
            supported=torch.exp(-400.*fz)
            slip=(df*supported).sum(1).clamp(max=.33)*(self.cnt>1)
            style-=cfg.slip_weight*slip
        rates=.09*e2(v[:,6:35])+.045*norm2(v[:,3:6])+.55*e2(self.delta_action)
        rates+=.12*e2(self.prev)+.8*v[:,1].square()+1.3*v[:,36].square()+1.5*rollback.clamp(max=.3)
        rates+=.08*e2((e.qfrc_actuator.float()[:,6:35]/self.limits).clamp(-1.,1.))
        if cfg.risk:
            # Joint and actuator reserve, not a reward for one particular silhouette.
            gap_lim=torch.minimum(q[:,7:36]-self.joint_low,self.joint_high-q[:,7:36])
            prox=((.072-gap_lim)*15.).clamp(0.,2.).square().sum(-1)
            peak_effort=(e.qfrc_actuator.float()[:,6:35].abs()/self.limits-.80).clamp(0.,.30)
            rates+=cfg.risk*(.95*prox+11.*norm2(peak_effort)+.12*e2(self.delta_action))
        fail=((body[:,2]<anchor[2]-.165)|(body[:,2]>anchor[2]+.17)|
              (upper_z<.27)|(rel[:,0]>target_gap+.40)|(rel[:,0]<target_gap-.34)|
              (rel[:,1].abs()>.35)|(body[:,1].abs()>.60)|(ball[:,1].abs()>.67)|
              (rollback>.39)|(ball[:,2]<self.sc.radius-.06)|
              (~torch.isfinite(q).all(1))|(~torch.isfinite(v).all(1)))
        if cfg.min_speed>0.:
            fail=fail|((self.cnt>135)&(progress<cfg.min_speed*(.02*self.cnt.float()-1.)))
        timeout=(self.cnt>=self.horizon)&~fail
        done=timeout|fail
        rew=(alive+motion+style+gait-rates-.85).clamp(-6,15)*.2-cfg.term*fail
        rew=torch.nan_to_num(rew,nan=-cfg.term)
        self.returns+=rew
        info=torch.stack((rew,self.cnt.float(),progress,bp,vx,torso_pitch,
                          gap.min(1).values,fz.max(1).values,rel[:,1],e2(self.delta_action),done.float()),1).detach()
        if reset: self.reset(done)
        return rew,done,timeout,info
