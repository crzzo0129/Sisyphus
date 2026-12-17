"""A single 50 Hz residual policy from hand contact through chest support.

The clock supplies a high-rate controller's reference, with short previews.
No phase reset or external support is used inside any simulated episode.
"""
import torch
import numpy as np
from .motion import read
from .task import e2,norm2

# The tactile features occupy exactly these masked inputs. Zero their weights
# only for the new tactile run, retaining its inertial parent's initial policy.
@torch.no_grad()
def zero_tactile(net):
    assert net[0].weight.shape[1]==208
    idx=[1,2,3,4,6,7,8,9,72,73,74,*range(107,113)]
    net[0].weight[:,idx]=0.

class Transfer:
    terminal_time=True
    def __init__(self,eng,sc,cfg):
        self.eng=eng
        self.m=m=eng.m
        self.n=n=eng.n
        self.sc=sc
        self.cfg=cfg
        dev=self.device=eng.device
        self.mode=cfg.mode
        self.arr=lambda x:torch.as_tensor(x,device=dev,dtype=torch.float32)
        z=read(cfg.motion)
        assert z['meta']['mode']=='transfer'
        self.refq=self.arr(z['q'])
        self.refv=self.arr(z['v'])
        self.refu=self.arr(z['u'])
        self.loads=self.arr(z['loads'])
        self.frames=len(self.refq)
        self.summit=z['meta'].get('task')=='summit'
        self.deck=cfg.deck_weight
        if self.deck:
            if not self.summit or cfg.inputs not in ('full','kinematic'):raise ValueError('incompatible stance curriculum')
            # First interval after the last unambiguously single-support frame.
            force=np.asarray(z['loads'])
            self.both=int(np.flatnonzero(force[:,3:5].min(1)<50.)[-1])+1
            self.relax=int(np.flatnonzero(force[:,:2].sum(1)>2.)[-1])+1
            if not self.relax<=self.both<self.frames-120:raise ValueError('No settling interval')
            self.up=self.arr(-m.opt.gravity/9.81)
            if cfg.exchange:
                brace=np.flatnonzero(force[:,2]>10.)
                if not len(brace):raise ValueError("Missing vest interval")
                self.engage=int(brace[0])
                self.exit=int(brace[-1])
                assert 125<self.engage<self.exit<self.relax-175
            print('Stance curriculum',self.both*.02,'s, release',self.relax*.02,'s',flush=True)
        self.last=self.frames-1
        if cfg.landing:
            bodies=[int(m.geom(side+'_foot').bodyid[0]) for side in ('left','right')]
            self.ankles=torch.as_tensor(bodies,device=dev,dtype=torch.long)
            assert all(m.geom(side+'_foot').quat[0]==1. for side in ('left','right'))
        self.offset=torch.zeros(n,device=dev,dtype=torch.long)
        self.choice_deadline=0
        self.release_offset=0
        if cfg.alternate:
            # Two full references with identical start and scene. A decision may
            # change *only* reference indices. No simulator states are copied.
            other=read(cfg.alternate)
            for k in ('mode','head','vest','grade','seconds','mass','slope','period'):
                if z['meta'].get(k)!=other['meta'].get(k):
                    raise ValueError('Incompatible alternatives: '+k)
            if self.deck:
                alt_force=np.asarray(other['loads'])
                alt_relax=int(np.flatnonzero(alt_force[:,:2].sum(1)>2.)[-1])+1
                alt_both=int(np.flatnonzero(alt_force[:,3:5].min(1)<50.)[-1])+1
                if alt_both!=self.both or alt_relax>alt_both:
                    raise ValueError('Incompatible final stance clocks')
                self.release_offset=alt_relax-self.relax
            first=self.frames
            for field,key in (('refq','q'),('refv','v'),('refu','u'),('loads','loads')):
                a=getattr(self,field)
                b=self.arr(other[key])
                assert a.shape==b.shape
                diff=torch.nonzero(torch.any(a!=b,dim=1)).reshape(-1)
                if diff.numel():first=min(first,int(diff[0]))
                setattr(self,field,torch.cat((a,b),dim=0))
            # 11 frames of preview are visible, so commit before they diverge.
            self.choice_deadline=first-11
            if self.choice_deadline<1:raise ValueError('The references have no common lead-in')
        self.horizon=cfg.horizon
        self.initq=self.refq[:1]
        self.rest=self.refq[0,7:36]
        self.leg=torch.as_tensor([m.geom(k+'_foot').id for k in ('left','right')],device=dev)
        self.torso=m.body('torso_link').id
        self.act_scale=cfg.action_scale*self.arr([.55,.35,.31,.54,.34,.25]*2+[.32,.31,.31]+[.46,.4,.36,.50,.65,.76,.60]*2)
        self.lower=self.arr(m.actuator_ctrlrange[:,0])
        self.upper=self.arr(m.actuator_ctrlrange[:,1])
        self.lo=self.arr(m.jnt_range[1:30,0])
        self.hi=self.arr(m.jnt_range[1:30,1])
        self.limits=self.arr(m.jnt_actfrcrange[1:30,1])
        if cfg.assurance or cfg.reserve:
            if not 0.<=cfg.reserve<.5:raise ValueError("Invalid fractional torque reserve")
            # All transmission ratios are +1. The command is held for 10 physics
            # steps, the largest PD request often occurs at its leading edge.
            np.testing.assert_array_equal(m.actuator_gear[:,0],1.)
            np.testing.assert_allclose(m.actuator_biasprm[:,1],-m.actuator_gainprm[:,0])
            self.kp=self.arr(m.actuator_gainprm[:,0])
            self.kd=self.arr(-m.actuator_biasprm[:,2])
        self.cnt=torch.zeros(n,device=dev,dtype=torch.long)
        self.phase=self.cnt.clone()
        self.prev=torch.zeros(n,29,device=dev)
        def zeros():return torch.zeros(n,device=dev)
        self.velocity_ema=zeros()
        self.start=zeros()
        self.maxpos=zeros()
        self.x0=zeros()
        self.returns=zeros()
        self.estimate=None
        self.stabilizer=None
        if cfg.balance_gain or cfg.servo_gain:
            from .balance import Stabilizer
            self.stabilizer=Stabilizer(self)
        if cfg.inputs=='kinematic':
            from .leg_state import Estimate
            self.estimate=Estimate(self)
        self.tactile=(cfg.inputs=='tactile')
        if self.tactile:
            if self.eng.gauge is None:
                raise ValueError('Tactile feedback needs substep contact gauges, use stone.screen for native tests')
            self.touch=torch.zeros(n,9,device=dev)
            self.slow=self.touch.clone()
        self.reset_all()
        self.obs_dim=self.observe().shape[-1]
        self.metrics=['reward','length','progress','vball','vbody','pitch','tracking','height','lateral','action','end']

    def choose(self,other):
        """Commit a branch before the preview can reveal any future choice."""
        if not self.cfg.alternate or bool((self.phase>self.choice_deadline).any()):
            raise ValueError('outside the common lead-in of two references')
        sel=torch.as_tensor(other,device=self.device,dtype=torch.bool).expand(self.n)
        self.offset=sel.long()*self.frames

    def offset_of(self,i):
        return i+self.offset if self.cfg.alternate else i

    def reset_all(self,deterministic=False,shift=0.):
        self.reset(torch.ones(self.n,device=self.device,dtype=torch.bool),deterministic,shift)

    def reset(self,done,deterministic=False,shift=0.):
        e=self.eng
        if deterministic:
            i=torch.full_like(self.phase,min(self.last,round(self.cfg.start_phase*self.frames)))
        else:
            moving=torch.rand(self.n,device=self.device)<self.cfg.moving_init
            i=torch.randint(max(self.frames-35,1),(self.n,),device=self.device)
            if self.deck:
                # Guarantee a substantial number of last-step transitions during
                # learning. Full native tests launch only from frame zero.
                landing=torch.randint(self.relax-275,self.both+90,(self.n,),device=self.device)
                u=torch.rand(self.n,device=self.device)
                if self.cfg.exchange:
                    # Shortened starts for training only. Balance samples around
                    # both ends of the nominal brace, not only the final stance.
                    shift=torch.randint(-118,46,(self.n,),device=self.device)
                    i=torch.where(u<.29,landing,i)
                    i=torch.where((u>=.29)&(u<.44),self.engage+shift,i)
                    i=torch.where((u>=.44)&(u<.67),self.exit+shift,i)
                else:i=torch.where(u<.44,landing,i)
            i=torch.where(moving,i,0)
        self.phase=torch.where(done,i,self.phase)
        if self.cfg.alternate:
            route=(torch.full_like(self.phase,self.cfg.branch) if deterministic
                   else torch.randint(2,(self.n,),device=self.device))
            self.offset=torch.where(done,route*self.frames,self.offset)
            i=self.offset_of(i)
        q=self.refq[i].clone()
        v=self.refv[i].clone()
        if deterministic:q[:,37]+=shift
        elif self.cfg.noise:
            g=self.cfg.noise
            a=(torch.rand((self.n,4),device=self.device)*2-1)*g
            q[:,36]+=a[:,0].abs()
            q[:,37]+=a[:,1]
            v[:,0]+=a[:,2]*5
            v[:,1]+=a[:,3]*5
        if not deterministic and self.cfg.reset_jitter:
            # Independently sampled start-state perturbations, never mid-step.
            # Moving initializations keep the lighter noise schedule above.
            scale=(i.remainder(self.frames)==0).float()*self.cfg.reset_jitter
            z=(torch.rand((self.n,6),device=self.device)*2.-1.)
            q[:,36]=self.refq[i,36]+torch.where(scale>0.,.012*z[:,0].abs()*scale,q[:,36]-self.refq[i,36])
            q[:,37]=self.refq[i,37]+torch.where(scale>0.,.020*z[:,1]*scale,q[:,37]-self.refq[i,37])
            v[:,0:2]=torch.where((scale>0.)[:,None],self.refv[i,0:2]+.018*z[:,2:4]*scale[:,None],v[:,0:2])
            v[:,35:37]+=.018*z[:,4:6]*scale[:,None]
            q[:,7:36]+=scale[:,None]*(.0015*torch.randn_like(q[:,7:36])).clamp(-.004,.004)
        for field,val in ((e.qpos,q),(e.qvel,v),(e.qacc_warmstart,torch.zeros_like(v))):
            field.copy_(torch.where(done[:,None],val,field))
        e.time.copy_(torch.where(done,0.,e.time))
        if self.estimate is not None:self.estimate.reset(done,q,i)
        if self.tactile:
            self.touch=torch.where(done[:,None],0.,self.touch)
            self.slow=torch.where(done[:,None],0.,self.slow)
        self.prev=torch.where(done[:,None],0.,self.prev)
        self.cnt=torch.where(done,0,self.cnt)
        self.start=torch.where(done,q[:,36],self.start)
        self.x0=torch.where(done,self.refq[i,36],self.x0)
        self.maxpos=torch.where(done,q[:,36],self.maxpos)
        self.velocity_ema=torch.where(done,v[:,35],self.velocity_ema)
        self.returns=torch.where(done,0.,self.returns)

    def sense(self):
        """Only normal loads in the completed 20 ms interval, no future reads."""
        f=self.eng.gauge.force.clip(0.,1500.).mean(1)
        cells=f[:,:18].reshape(self.n,2,3,3)
        total=cells.sum((2,3))
        # Normalized horizontal and vertical centre-of-pressure offsets for each
        # 3 by 3 palm. The 10 N denominator floor attenuates unloaded cells.
        y=cells[:,:,2,:].sum(-1)-cells[:,:,0,:].sum(-1)
        z=cells[:,:,:,2].sum(-1)-cells[:,:,:,0].sum(-1)
        cop=torch.stack((y,z),dim=-1)/total.clamp(min=10.).unsqueeze(-1)
        self.touch=torch.cat((total/75.,f[:,19:20]/85.,f[:,22:24]/300.,cop.flatten(1)*3.),dim=1)
        self.slow=.82*self.slow+.18*self.touch

    def observe(self,qobs=None,vobs=None,*,privileged=False):
        e=self.eng
        q=(e.qpos if qobs is None else qobs).float()
        v=(e.qvel if vobs is None else vobs).float()
        clock=self.phase.clamp(max=self.last)
        i=self.offset_of(clock)
        r=self.refq[i]
        w=self.refv[i]
        loc=q[:,36:39]-q[:,:3]
        goal=r[:,36:39]-r[:,:3]
        j=self.offset_of((clock+4).clamp(max=self.last))
        k=self.offset_of((clock+11).clamp(max=self.last))
        gap=q[:,36]-self.start-(r[:,36]-self.x0)
        tick=torch.stack((clock.float()/self.last,4.*q[:,1],10.*(q[:,2]-r[:,2]),gap*4.,
                    self.velocity_ema*3.,w[:,35]*3.,6.*(q[:,37]-r[:,37])),dim=-1)
        off=(loc-goal)*15.
        base_v=2.*(v[:,:3]-w[:,:3])
        ball_v=v[:,35:41]
        if not privileged and self.cfg.inputs in ('inertial','robot','tactile','kinematic'):
            # Preserve dimensionality for transfer of the actor. Remove ball position,
            # velocity, orientation, integrated progress and all derived observations.
            tick[:,3:5]=0.
            tick[:,6]=0.
            off=torch.zeros_like(off)
            ball_v=torch.zeros_like(ball_v)
        if not privileged and self.cfg.inputs in ('inertial','tactile'):
            # Ideal IMU attitude, body angular velocity and 29 joint encoders.
            # The motion clock and its fixed reference do not sense the world.
            tick[:,1:3]=0.
            base_v=torch.zeros_like(base_v)
        if not privileged and self.estimate is not None:
            tick[:,1]=(r[:,1]+self.estimate.delta[:,1])*4.
            tick[:,2]=10.*self.estimate.delta[:,2]
            base_v=2.*self.estimate.rate
        if not privileged and self.tactile:
            # Reuse 17 masked scalars. The clock and future reference are
            # unchanged. The pressure channels do not include sphere pose.
            tick[:,1:5]=self.touch[:,:4]
            tick[:,6]=self.touch[:,4]
            off=self.touch[:,5:8]
            base_v=torch.cat((self.touch[:,8:],self.slow[:,:2]),dim=1)
            ball_v=torch.cat((self.slow[:,2:3]/2.2,self.slow[:,3:5]/2.2,
                              self.slow[:,5:7],self.slow[:,7:8]-self.slow[:,8:]),dim=1)
        if self.deck:
            # Fade sphere tracking after reference release. This avoids chasing
            # an object that a successful controller should have left alone.
            delta=clock-self.relax
            if self.release_offset:
                delta=delta-(self.offset>0).long()*self.release_offset
            mix=(delta.float()/34.).clamp(0.,1.)
            retain=1.-mix
            off=off*retain[:,None]
            ball_v=ball_v*retain[:,None]
            tick[:,3:7]=tick[:,3:7]*retain[:,None]
            # Do not let the terminal upright signal reintroduce the true
            # pelvis translation for an actor with a leg-only state estimate.
            if privileged or self.estimate is None:
                tick[:,2]=retain*tick[:,2]+mix*10.*((q[:,:3]-r[:,:3])*self.up).sum(1)
        x=torch.cat((tick,off,(q[:,3:7]-r[:,3:7])*7.,
            (q[:,7:36]-r[:,7:36])*5.,(r[:,7:36]-self.rest)*1.5,
            base_v,.7*v[:,3:6],.25*v[:,6:35],
            2.2*ball_v[:,:3],ball_v[:,3:],self.prev,
            (self.refq[j,7:36]-r[:,7:36])*5.,(self.refq[k,7:36]-r[:,7:36])*3.,
            self.loads[i,:3]/75.,self.loads[j,:3]/75.,self.loads[i,3:5]/270.),dim=1)
        return torch.nan_to_num(x).clamp_(-6.,6.)

    def apply(self,raw):
        j=self.offset_of(self.phase.clamp(max=self.last))
        p=self.cfg
        filtered=p.smooth*self.prev+(1.-p.smooth)*raw.clamp(-1.8,1.8)
        self.delta_action=filtered-self.prev
        self.prev=filtered
        base=p.prior*self.refu[j]+(1.-p.prior)*self.rest
        if self.stabilizer is not None:
            base=base+self.stabilizer.correction(j,self.eng.qpos,self.eng.qvel,self.refq[j],self.refv[j])
        self.eng.ctrl.copy_((base+filtered*self.act_scale).clamp(self.lower,self.upper))
        if p.assurance or p.reserve:
            u=self.eng.ctrl.float()
            req=self.kp*(u-self.eng.qpos[:,7:36].float())-self.kd*self.eng.qvel[:,6:35].float()
            self.request=req.abs()/self.limits
            if p.reserve:
                # Project only the requested position at the leading control edge.
                # The actuator and all ten integration steps are left unchanged.
                # The reward still penalizes the original request.
                bound=(1.-p.reserve)*self.limits
                fix=(req.clamp(-bound,bound)-req)/self.kp
                self.eng.ctrl.copy_((u+fix).clamp(self.lower,self.upper))
        self.eng.step()

    def contact(self,i):
        if self.sc.pivot:
            from .pivot import contact_score
            return contact_score(self,i)
        f=self.eng.gauge.force.clip(0.,1800.)
        expected=self.loads[i,:3]
        fn=f[:,:,:18].view(self.n,-1,2,9)
        palm=fn.sum(-1)
        portions=fn/palm.unsqueeze(-1).clamp(min=1.)
        nr=torch.cat((palm,f[:,:,19:20]),dim=-1)
        mean=nr.mean(1)
        target=expected.sum(-1)
        load=nr.sum(-1)
        ratio=mean/mean.sum(1,keepdim=True).clamp(min=5.)
        want=expected/target[:,None].clamp(min=5.)
        share=torch.exp(-3.2*norm2(ratio-want))
        match=torch.exp(-.00068*norm2(mean-expected))
        # A step lasts 20 ms. Limit the contribution of an impulse before
        # averaging. Flight and recontact within a step are not hard failures.
        measured=(load.clamp(max=100.).mean(1) if self.cfg.contact_window else load.amin(1))
        sustain=(measured/target.clamp(min=15.)*1.8).clamp(0.,1.)
        peak=(load.max(1).values-167.).clamp(0.,250.)/95.
        spread=(1.-portions.square().sum(-1))*(palm/18.).clamp(max=1.)
        patch=(spread*palm).sum((1,2))/palm.sum((1,2)).clamp(min=25.)
        unsafe=f[:,:,[18,20,21]].sum(-1).mean(1)
        slide=f[:,:,24:26].sum((1,2))/f[:,:,22:24].sum((1,2)).clamp(min=75.)
        support=0.
        if self.cfg.assurance:
            # The foot-support criterion is independent of hand release.
            low=measured
            feet=f[:,:,22:24].sum(-1).amin(1)
            support=self.cfg.assurance*(.68*((low-10.)/14.).clamp(0.,1.)
                     -1.8*((18.-low)/18.).clamp(0.,1.)-.65*((60.-feet)/60.).clamp(0.,1.))
        if self.cfg.handover:
            # Concentrate pressure redistribution on the planned vest interval.
            # Keep hands active and measure the load on the selected time scale.
            active=((expected[:,2]-8.)/24.).clamp(0.,1.)
            fraction=ratio[:,2]
            shape=torch.exp(-19.*(fraction-.635).square())
            low_chest=((28.-mean[:,2])/28.).clamp(0.,1.)
            absent=((12.-palm.sum(-1).mean(1))/12.).clamp(0.,1.)
            drop=((19.-measured)/19.).clamp(0.,1.)
            support+=self.cfg.handover*(active*(1.3*shape-.85*low_chest-.48*absent)-.84*drop)
        if self.cfg.exchange:
            # Penalize weak peaks as well as missed contact at any one of the
            # ten solver steps. Weight by reference, so release remains free.
            need=((target-9.)/23.).clamp(0.,1.)
            low=((31.-measured)/23.).clamp(0.,1.35)
            ripple=(load.amax(1)-load.amin(1)-34.).clamp(0.,160.)/55.
            span=(self.phase-self.exit).abs()
            near=((span<115)|((self.phase-self.engage).abs()<85)).float()
            support-=self.cfg.exchange*need*((1.25+1.6*near)*low.square()+.28*ripple.square())
        if self.cfg.mobility and self.summit:
            # At least one hand should still carry load in the inclination phase.
            # A heel strike must not leave the other foot unloaded too early.
            peak_hand=palm.amax(2)
            peak_hand=(peak_hand.clamp(max=65.).mean(1) if self.cfg.contact_window else peak_hand.amin(1))
            strong_foot=f[:,:,22:24].sum(-1).amin(1)
            support-=self.cfg.mobility*(.34*((18.-peak_hand)/18.).clamp(0.,1.)*((target>30.) & (expected[:,2]<4.)).float()
                                       +.23*((50.-strong_foot)/50.).clamp(0.,1.))
        if self.cfg.landing:
            # On these courses the cross-slope normal is identically zero.
            # Read the final pre-integration sole pose of each 20 ms window.
            if self.eng.cuda:
                w,x,y,z=self.eng.xquat[:,self.ankles].unbind(-1)
                tilt=2.*(y*z-w*x)
            else:tilt=self.eng.xmat[:,self.ankles,1,2].float()
            support_now=f[:,:,22:24].amax(1)
            expected_next=self.loads[self.offset_of((self.phase+3).clamp(max=self.last)),3:5]
            near=torch.maximum(support_now,expected_next).clamp(0.,48.)/48.
            lean=((tilt.abs()-.012)*36.).clamp(0.,2.)
            peak_foot=f[:,:,22:24].sum(-1).amax(1)
            impulse=((peak_foot-440.)/175.).clamp(0.,2.5)
            low=((55.-f[:,:,22:24].sum(-1).amin(1))/55.).clamp(0.,1.)
            landing=.62*(near*lean.square()).sum(1)+.48*impulse.square()+.32*low
        if self.summit:
            # Release is the goal once the ball coasts on the deck. A policy
            # must never be paid for chasing the ball with force at this point.
            free=(target<2.).float()
            sustain=sustain*(1.-free)
            support=support*(1.-free)-free*(load.amax(1)/22.).clamp(max=3.)
        if self.cfg.landing:support-=self.cfg.landing*landing
        if self.cfg.touchdown:
            # Contact frame approach speed comes from the elliptic normal
            # constraint. This term is a training cost, never an actor input.
            # Do not clip the measured peak at the older 877.5 N plateau.
            raw=self.eng.gauge.force
            feet=raw[:,:,22:24].sum(-1)
            approach=raw[:,:,27:29].sum(-1)
            excess=((feet.amax(1)-520.)/290.).clamp(0.,5.)
            power=((approach.amax(1)-24.)/95.).clamp(0.,6.)
            work=approach.sum(1)*self.sc.dt
            support-=self.cfg.touchdown*(.7*excess.square()+.40*power+.64*work.clamp(0.,2.5))
        return (.87*share+.65*match+.48*sustain+.58*patch-peak.square()+support
                -.025*unsafe.clamp(max=160.)-self.cfg.contact_slip*slide.clamp(max=.3))

    def step(self,raw,reset=True):
        i=self.offset_of(self.phase.clamp(max=self.last))
        self.apply(raw)
        if self.tactile:self.sense()
        e=self.eng
        cfg=self.cfg
        q=e.qpos.float()
        v=e.qvel.float()
        self.phase+=1
        self.cnt+=1
        j=self.offset_of(self.phase.clamp(max=self.last))
        r=self.refq[j]
        w=self.refv[j]
        if self.estimate is not None:self.estimate.update(q,i,j)
        rel=(q[:,36:39]-q[:,:3])-(r[:,36:39]-r[:,:3])
        diff=q[:,7:36]-r[:,7:36]
        pos=q[:,1:3]-r[:,1:3]
        ori=q[:,3:7]-r[:,3:7]
        bp=v[:,35]
        self.velocity_ema=.85*self.velocity_ema+.15*bp
        progress=q[:,36]-self.start
        gap=progress-(r[:,36]-self.x0)
        self.maxpos=torch.maximum(self.maxpos,q[:,36])
        rollback=self.maxpos-q[:,36]
        lateral=q[:,37]-r[:,37]
        # Time-indexed goals constrain both the residual policy's approach and
        # its terminal hold. A stationary pose at the initial state is penalized.
        track=(1.7*torch.exp(-140.*norm2(pos)-58.*norm2(ori))+
               1.1*torch.exp(-80.*e2(diff[:,:15]))+.65*torch.exp(-24.*e2(diff[:,15:]))+
               1.5*torch.exp(-105.*norm2(rel))+.7*torch.exp(-42.*lateral.square()))
        motion=(1.28*torch.exp(-28.*gap.square())+1.1*torch.exp(-28.*(self.velocity_ema-w[:,35]).square())+
                .74*torch.exp(-7.*norm2(v[:,:3]-w[:,:3]))+.42*torch.exp(-.55*e2(v[:,6:35]-w[:,6:35])))
        style=self.contact(i) if cfg.load_weight else 0.
        penalty=(.38*e2(self.prev)+.60*e2(self.delta_action)+.045*e2(v[:,6:35])+
                 1.1*rollback.clamp(max=.28)+.6*v[:,36].square())
        if cfg.risk:
            margin=torch.minimum(q[:,7:36]-self.lo,self.hi-q[:,7:36])
            tight=((.054-margin)*16.).clamp(0.,2.)
            tau=e.qfrc_actuator.float()[:,6:35].abs()/self.limits
            penalty+=cfg.risk*(.91*norm2(tight)+8.*norm2((tau-.84).clamp(0.,.2)))
        if cfg.burden:
            # Simulated end-of-tick torque and joint velocity are used only
            # for the training cost. Native evaluation integrates all substeps.
            # This discourages shoulder overload and positive mechanical work
            # without altering actuator capacity or the observation mask.
            tau=e.qfrc_actuator.float()[:,6:35]
            amps=tau.abs()/self.limits
            shoulder=torch.cat((amps[:,15:18],amps[:,22:25]),1)
            high=norm2(((shoulder-.70)/.30).clamp(0.,1.))
            power=(tau*v[:,6:35]).clamp(0.,300.).sum(1)
            penalty+=cfg.burden*(.72*high+.07*norm2(shoulder)+.00145*power.clamp(max=650.))
        if cfg.mobility:
            # Also score the linear 12 ms preview. None of these terms alter
            # the joint limits, plant or triggers used for native evaluation.
            def margin_cost(joints):
                free=torch.minimum(joints-self.lo,self.hi-joints)
                knees=torch.stack((joints[:,3],joints[:,9]),dim=1)
                return (.88*norm2(((.032-free)*23.).clamp(0.,1.2))+
                        .77*norm2(((.193-knees)*16.).clamp(0.,1.2)))
            penalty+=cfg.mobility*(margin_cost(q[:,7:36])+
                         .65*margin_cost(q[:,7:36]+.012*v[:,6:35]))
        if cfg.exchange:
            # Constant-velocity preview is a loss only. Keep a reserve before
            # the knee straightens during the switch back to the palms.
            knees=q[:,10:17:6]
            rates=v[:,9:16:6]
            clearance=knees+.027*rates.clamp(max=0.)
            h=((.226-clearance)*13.).clamp(0.,1.65)
            penalty+=cfg.exchange*(1.43*norm2(h))
        if cfg.assurance:
            stop=(self.phase>=self.frames-36).float()
            fast=norm2(v[:,35:38]).clamp(max=.015)
            penalty+=cfg.assurance*(12.*norm2((self.request-.87).clamp(0.,.45))+
                     1.8*stop*(1.-torch.exp(-730.*fast)))
        if self.deck:
            window=((self.phase-self.both+8.).float()/12.).clamp(0.,1.)
            stand=((self.phase-self.both-135.).float()/25.).clamp(0.,1.)
            velocity=norm2(v[:,:3]-w[:,:3])
            omega=norm2(v[:,3:6]-w[:,3:6])
            height=((q[:,:3]-r[:,:3])*self.up).sum(1)
            steady=(1.5*torch.exp(-380.*velocity-.46*omega)
                    +1.7*torch.exp(-650.*norm2(ori)-2800.*height.square())
                    +1.2*torch.exp(-190.*e2(diff[:,:15]))
                    +.72*torch.exp(-18.*e2(diff[:,15:]))
                    +1.4*stand*torch.exp(-1800.*norm2(v[:,:3])-4.*norm2(v[:,3:6])))
            track+=self.deck*window*steady
            penalty+=self.deck*window*(.45*e2(self.prev)+.4*e2(self.delta_action))
        low_z=(r[:,38]-.1 if self.summit else self.sc.radius-.05)
        fail=((pos[:,1].abs()>.13)|(pos[:,0].abs()>.34)|(norm2(ori)>.20)|
              (rel[:,0].abs()>.23)|(rel[:,1].abs()>.26)|(gap.abs()>.52)|
              (lateral.abs()>.38)|(rollback>.24)|(q[:,38]<low_z)|
              (~torch.isfinite(q).all(1))|(~torch.isfinite(v).all(1)))
        timeout=((self.cnt>=self.horizon)|(self.phase>=self.frames))&~fail
        done=timeout|fail
        reward=(track+cfg.drive*motion+cfg.load_weight*style-penalty-.9).clamp(-7.,17.)*.21-cfg.term*fail
        reward=torch.nan_to_num(reward,nan=-cfg.term)
        self.returns+=reward
        info=torch.stack((reward,self.cnt.float(),progress,bp,v[:,0],2.*q[:,5]+q[:,21],gap,q[:,2],
                          lateral,e2(self.delta_action),done.float()),dim=1).detach()
        if reset:self.reset(done)
        return reward,done,timeout,info
