"""Equal forewarning for arm-only and chest-assisted uphill pushing.

Requires study_setup.py caps and shoulder_caps.py seed. The measured load
decision and MuJoCo state are shared. Only after it do the policies receive
the future six-axis shoulder limit and its exact activation time. They may
start redistributing forces before the hardware changes. Hard clipping is
always enforced by MuJoCo. No new body, geometry or external force is used.
"""
import argparse, json, hashlib
from dataclasses import dataclass,replace,asdict
import numpy as np
import shoulder_caps as C
from grade_driver import PacedApproach
from bridge_ref import blend
from caps_energy import window

ROOT=C.OUTCAP.parent/'fair'
MODES=('hands','hybrid')
DT=.002
DURATION=47.8
STOP=55
HOLD=3.
HEIGHTS=(350,500)
GATE=24.196
SHARED='7e8ea62146b59bc5978c74b16f9d1043ee73e53abb4b2d9c0cb6a2368c3c39d0'

@dataclass(frozen=True)
class Policy:
    # 'onset' updates the planning box instantly at the physical event.
    # 'ramp' tapers smoothly before it. 'saturate' leaves plant saturation
    # active as a separate baseline. All choices are available at the gate.
    box: str='ramp'
    reserve: float=.06
    taper: float=.76
    voluntary: float=23.5
    speed: float=.145
    lift_mm: int=0
    width_mm: int=0
    pair: float=0.
    fade: float=2.36
    share_after: float=.91
    shear: float=0.
    lower: float=32.
    reach_mm: int=0
    pitch: float=0.
    pelvis_mm: int=0
    alt_rate: float=1.
    follow: float=.8
    yawref: float=.12
    yaw_cost: float=.015
    bias: float=0.
    capture: float=1.5
    stance: float=.65
    side: float=3.3
    def planning_limit(self,elapsed,lead,cap):
        u=self.voluntary
        target=min(u,cap*(1.-self.reserve))
        if self.box=='saturate':return u
        if elapsed>=lead-1.e-10:return target
        if self.box=='onset':return u
        if self.box!='ramp':raise ValueError(self.box)
        width=min(lead,self.taper)
        if width<=1.e-9:return u
        return u+(target-u)*blend(1.+(elapsed-lead)/width)

PLANS={
    'standard':Policy(box='onset'),
    'clip':Policy(box='saturate'),
    'ramp':Policy(),
    'budget':Policy(voluntary=15.04),
    'slow':Policy(speed=.125,lift_mm=20),
    'close':Policy(speed=.13,lift_mm=25,width_mm=-12,reach_mm=-22),
    'two':Policy(pair=1.),
    'high':Policy(pair=1.,lift_mm=45),
    'glide':Policy(pair=1.,lift_mm=45,shear=-.16),
    'glide_slow':Policy(pair=1.,lift_mm=45,shear=-.16,speed=.125),
    'glide_clip':Policy(pair=1.,lift_mm=45,shear=-.16,box='saturate'),
}

class Prepared(PacedApproach):
    """Fade the alternating palm path toward simultaneous contact.

    During the early approach each hand still unloads on its return.
    Redistribute load only once the remaining radial clearance is small.
    Lateral/vertical/normal palm motion, not actuator torques, is requested.
    Both palms then slide over the material of the rotating ball.
    """
    def at(self,t):
        p=self.policy
        if not p.pair and p.alt_rate==1.:return super().at(t)
        w=blend((t-self.plan.switch)/p.fade)
        if not w:return super().at(t)
        h=p.pair*w
        g=self.g
        self.g=replace(g,hand_clear=g.hand_clear*(1.-h),
            recover=g.recover*(1.-h)*(1.+w*(p.alt_rate-1.)))
        try:vals=super().at(t)
        finally:self.g=g
        if p.pair:
            alpha=blend((h-p.share_after)/(1.-p.share_after))
            vals[7][:]+=(.5-vals[7])*alpha
        return vals

def design(r,o,mode,spec,gate,xml):
    p,c,plan,grade,config=C.parameters(C.DEFAULTS[MODES.index(mode)])
    if mode=='hands':assert p.share==0. and p.trigger<0. and p.hz==.735
    if mode=='hybrid':assert p.share>.5 and p.trigger>0.
    # A gap offset changes the approach distance for an arm-only profile.
    # The chest profile must retain its actual contact target.
    gap=p.gap+(spec.reach_mm*.001 if mode=='hands' else 0.)
    p=replace(p,cycles=float(gate['cycle']),switch=gate['trigger_s'],duration=DURATION,stop=STOP,
        speed=spec.speed,hz=p.hz+spec.lift_mm*.001,hy=p.hy+spec.width_mm*.001,
        gap=gap,follow_pos=spec.follow,ang=p.ang+spec.pitch,pz=p.pz+spec.pelvis_mm*.001,
        lateral=spec.side)
    c=replace(c,load_min=spec.lower,capture=spec.capture,mu_diag=spec.stance,
        yawref=spec.yawref,eweight=spec.yaw_cost,bias=spec.bias)
    if hasattr(spec,'reshape'):p,c=spec.reshape(mode,p,c)
    assert C.world_xml(r.scene,o,p,r.surface)==xml
    local=C.Local(r,o,p,c)
    if spec.pair or spec.alt_rate!=1.:
        ref=Prepared(local.m,local.ref.g,local.ref.cfg,o,p).attach(c,local.d)
        ref.policy=spec
        local.ctl.ref=local.ref=ref
    return local,p,c

def rid(tag,lead_ms,cap):return '%s_d%04d_c%02d'%(tag,lead_ms,cap)
def path(tag,lead_ms,cap):return ROOT/(rid(tag,lead_ms,cap)+'.json')
def trace(path,mode):return path.with_name(path.stem+'_'+mode+'.npz')
def read(path):return json.loads(path.read_text(encoding='utf8'))
def dump(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')

def judge(r,front,back,bad,gate,mode,why,cap,lead_ms,planned):
    a=C.combine(front,back)
    z=C.evaluate(a,gate,'prepared',cap,mode,why,r.scene,bad,SHARED)
    t=back['t'];q=back['qpos'];v=back['qvel'];n=back['N']
    delta=q[:,36:39]-q[0,36:39]
    g=r.world_gravity
    rise=-delta@g/np.linalg.norm(g)
    t0=gate['trigger_s'];event=t0+lead_ms*.001
    post=t>=event-1.e-9
    last=t>=DURATION-HOLD-1.e-9
    cr=(t>=max(event,28.52)-1.e-9)&(t<41.44-1.e-9)
    raw=(back['ctrl']-q[:,7:36])*r.m.actuator_gainprm[:,0]
    shoulder=abs(back['tau'][:,C.IDX])
    clip=(abs(raw[:,C.IDX]-back['tau'][:,C.IDX])>1.e-7).any(axis=1)
    if not np.allclose(np.clip(raw[:,C.IDX],-back['active_cap'][:,None],back['active_cap'][:,None]),
                       back['tau'][:,C.IDX],atol=1.e-9,rtol=0.):
        raise AssertionError('The reconstructed servo demand does not match the actual shoulder moments.')
    share=lambda mask:float(100.*n[mask,2].sum()/max(n[mask,:3].sum(),1.e-9)) if mask.any() else None
    upper=n[:,:3].sum(axis=1)
    broad=(n[:,0]>=10.)&(n[:,1]>=10.)
    z.update(peak_height_mm=float(1000.*rise.max()),final_height_mm=float(1000.*rise[-1]),
        post_event_peak_Nm=float(shoulder[post].max()) if post.any() else None,
        post_event_clip_pct=float(100.*clip[post].mean()) if post.any() else None,
        post_event_clip_steps=int(clip[post].sum()),post_event_steps=int(post.sum()),
        post_event_demand_peak_Nm=float(abs(raw[post][:,C.IDX]).max()) if post.any() else None,
        post_event_plan_peak_Nm=float(planned[post].max()) if post.any() else None,
        pre_event_plan_min_Nm=float(planned[~post].min()) if (~post).any() else None,
        max_chest_N=float(n[:,2].max()),max_upper_N=float(upper.max()),
        post_event_chest_pct=share(post),late_cruise_chest_pct=share(cr),tail_chest_pct=share(last),
        paired_palm_frames_pct=float(100.*broad[cr].mean()) if cr.any() else None,
        sustained_vx_mps=float(abs(v[last,35]).max()) if last.any() else None,
        sustained_vy_mps=float(abs(v[last,36]).max()) if last.any() else None,
        sustained_height_mm=float(1000.*rise[last].min()) if last.any() else None,
        sustained_range_x_mm=float(1000.*np.ptp(delta[last,0])) if last.any() else None,
        sustained_range_y_mm=float(1000.*np.ptp(delta[last,1])) if last.any() else None)
    role=(z['max_chest_N']<=1.e-5) if mode=='hands' else ((z['late_cruise_chest_pct'] or 0.)>=50.)
    hold=(z['complete'] and last.sum()==round(HOLD/DT) and z['sustained_vx_mps']<=.010
          and z['sustained_vy_mps']<=.020 and z['sustained_range_x_mm']<=20.
          and z['sustained_range_y_mm']<=20.)
    safe=(upper>=10.)&(n[:,3:5].sum(axis=1)>=10.)&(n[:,5]>=10.)&(n[:,6]<=1.e-5)
    safe&=(abs(q[:,37])<=.1)&(back['qmargin']>=-1.e-6)
    safe&=(np.maximum.accumulate(delta[:,0])-delta[:,0]<=.02)
    if mode=='hands':safe&=n[:,2]<=1.e-5
    safe=np.logical_and.accumulate(safe)
    z.update(mode_achieved=bool(role),held_3s=bool(hold),heights={})
    for mm in HEIGHTS:
        h=mm/1000.
        hit=np.flatnonzero(rise>=h)
        reach=bool(len(hit))
        arrive=bool(reach and safe[hit[0]])
        sustain=bool(hold and reach and z['sustained_height_mm']>=mm-1.e-7)
        if mode=='hybrid' and arrive:
            active=(t>=28.52-1.e-9)&(t<=t[hit[0]])
            arrive=(share(active) or 0.)>=50.
        z['heights'][str(mm)]=dict(reached=reach,arrival_clean=bool(arrive),held=sustain,
            passed=bool(z['strict'] and sustain and role and arrive),
            energy=window(back,h,g,t0) if reach else None)
    z['original_strict']=z['strict'];z['original_task']=z['task']
    for key,ok in (('mode',role),('hold_3s',hold),
                   ('height_350',z['heights']['350']['held']),('height_500',z['heights']['500']['held'])):
        if not ok:z['failed_checks'].append(key)
    z['task']=bool(z['original_task'] and role and z['heights']['500']['held'])
    z['strict']=z['heights']['500']['passed']
    z['status']='pass' if z['strict'] else 'quality' if z['task'] else 'fail'
    return z

class World:
    def __init__(self):
        self.r,self.o,_,_,self.xml=C.robot(C.DEFAULTS[1])
        front,gate,bad,state,why=C.load_prefix(C.OUTCAP/'common25.npz')
        assert not why and gate['trigger_s']==GATE and C.digest(state)==SHARED
        assert self.r.scene.dt==DT and len(front['t'])==round(GATE/DT)
        self.front,self.gate,self.bad,self.state=front,gate,bad,state
        self.model_hash=hashlib.sha256(self.xml.encode('utf8')).hexdigest()

    def simulate(self,tag,spec,lead_ms,cap,mode,retain=True):
        assert lead_ms%2==0 and lead_ms>=0 and 3<=cap<=25
        r=self.r
        C.physical_cap(r.m,25)
        C.verify_state(r.m,r.d,self.state)
        local,p,c=design(r,self.o,mode,spec,self.gate,self.xml)
        auxiliary=spec.prepare(local,mode,cap,lead_ms) if hasattr(spec,'prepare') else None
        start=len(self.front['t']);end=round(DURATION/DT)
        onset=start+lead_ms//2
        back=C.allocate(end-start);bad=self.bad.copy()
        planned=np.zeros(end-start)
        why='complete';done=0
        for i in range(start,end):
            j=i-start
            if i==onset:C.physical_cap(r.m,cap)
            lim=spec.planning_limit(j*DT,lead_ms*.001,cap)
            local.ctl.tmin[C.IDX]=-lim
            local.ctl.tmax[C.IDX]=lim
            planned[j]=lim
            if spec.shear:
                local.ctl.k=replace(local.ctl.k,lift_ratio=spec.shear*blend(j*DT/spec.fade))
            try:err=C.step(r,back,j,i,local,cap if i>=onset else 25,bad)
            except (RuntimeError,ValueError,np.linalg.LinAlgError) as exc:
                why='QP '+repr(exc);break
            done=j+1
            if err:why=err;break
        if not done:raise RuntimeError(why)
        back=C.truncate(back,done)
        z=judge(r,self.front,back,bad,self.gate,mode,why,cap,lead_ms,planned[:done])
        z.update(reference=asdict(p),rule=asdict(c))
        aux={}
        if auxiliary:
            z['anticipation'],aux=auxiliary(done)
        if retain:np.savez_compressed(trace(path(tag,lead_ms,cap),mode),**back,planned=planned[:done],**aux)
        print(rid(tag,lead_ms,cap),mode,z['status'],'t %.3f height %.2fcm foot %.1fN upper %.1fN q %+.4f'%(
            z['t_end'],z['final_height_mm']*.1,z['min_foot_N'],z['min_contact_N'],z['qmargin_rad']),
            'cause',why,'checks',z['failed_checks'],flush=True)
        return z

    def run(self,tag,spec,lead_ms,cap,modes=MODES,skip=False,retain=True):
        ROOT.mkdir(exist_ok=True,parents=True)
        out=path(tag,lead_ms,cap)
        info=dict(schedule='prepared',lead_ms=lead_ms,cap_Nm=cap,policy=tag,parameters=asdict(spec),
            shoulder_joint_ids=(1+C.IDX).tolist(),initial_model_sha256=self.model_hash,
            prefix='../caps/common25.npz',gate=self.gate,shared_state_sha256=SHARED,hold_s=HOLD,
            duration=DURATION,stop_cycle=STOP,thresholds=C.LIMITS,heights_mm=list(HEIGHTS),branches={})
        if out.is_file() and skip:
            old=read(out)
            assert all(old[k]==v for k,v in info.items() if k!='branches')
            info=old
        for mode in modes:
            if skip and mode in info['branches'] and (not retain or trace(out,mode).is_file()):continue
            z=self.simulate(tag,spec,lead_ms,cap,mode,retain)
            info['branches'][mode]=z
            dump(out,info)
        return info

def audit(pattern='*',skip=False):
    import cap_replay as R
    R.OUTCAP=ROOT
    m=C.mj.MjModel.from_xml_path(str(C.ROOT_OUT/(C.DEFAULTS[1]+'.xml')))
    gm=read(C.ROOT_OUT/(C.DEFAULTS[1]+'.json'))
    labels=C.terrain.contact_labels(m,C.terrain.Surface(C.terrain.Grade(**gm['grade'])))
    cache={}
    for file in sorted(ROOT.glob(pattern+'_d????_c??.json')):
        meta=read(file);dest=ROOT/'checks'/file.name
        if skip and dest.exists() and dest.stat().st_mtime>=file.stat().st_mtime:continue
        R.EVENT_INDEX=round(GATE/DT)+meta['lead_ms']//2
        p=R.check(file,cache,m,labels)
        assert p['ok']
        for mode,check in p['branches'].items():
            z=meta['branches'][mode]
            if check['raw_clipped_frames']!=z['post_event_clip_steps']:
                raise AssertionError((file.name,mode,check['raw_clipped_frames'],z['post_event_clip_steps']))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('op',choices=('sweep','audit'))
    ap.add_argument('--policies',nargs='+',choices=tuple(PLANS),default=['standard'])
    ap.add_argument('--leads',nargs='+',type=int,default=[4324])
    ap.add_argument('--caps',nargs='+',type=int,default=[7,10,13,25])
    ap.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    ap.add_argument('--pattern',default='*')
    ap.add_argument('--skip-existing',action='store_true')
    args=ap.parse_args()
    if args.op=='audit':audit(args.pattern,args.skip_existing)
    else:
        w=World()
        for ms in args.leads:
            for cap in args.caps:
                for tag in args.policies:
                    w.run(tag,PLANS[tag],ms,cap,args.modes,args.skip_existing)
