"""Integrate full-body walking with early hand clearance and real load audit.

The original whole-body solver lives in ../gait_seed. This module imports
the solver read-only, keeps both feet floating, submits only position-servo
commands, and records every physical step of the free robot and free sphere.
"""
import os,sys
sys.dont_write_bytecode=True
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import json,math,csv,time,argparse,itertools
from dataclasses import dataclass,asdict,replace
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco as mj
HERE=Path(__file__).resolve().parent
OUT=HERE/'outputs'
GAIT=HERE.parent/'gait_seed'
sys.path.insert(0,str(HERE/'solver'))
from scene import Scene,build_xml,SIDES,vec
from walk import Walk,Walker,Controller,Gains,clock,smooth

@dataclass(frozen=True)
class Pad:
    count:int=9
    # Keep nominal pad geometry from the Stage 3 nine-element model.
    exact:bool=False
    # Surface stiffness parameters, as in the 7-site or 9-site baseline.
    solimp:str='.90 .95 .002'
    radius:float=.016
    y:float=.038
    z:float=.027
    gap_bias:float=0.
    hinge:float=0.
    rise:float=0.
    retract:float=0.
    end:float=0.
    blend:float=0.
    hand_tau:float=0.
    tilt:float=0.
    roll:float=0.
    force_delay:float=0.
    min_N:float=0.
    max_N:float=135.
    normal_weight:float=0.
    cup:float=0.
    min_share:float=.0
    knee_guard:float=0.
    knee_min:float=.15
    ankle_guard:float=0.
    ankle_min:float=.02
    foot_align:float=0.
    x_capture:float=0.
    y_capture:float=0.
    adapt_tau:float=.12
    stance_dx:float=0.
    stance_dy:float=0.
    arm_ratio:float=1.
    phase_push:float=0.
    shoulder_weight:float=0.
    upright_on_stop:float=0.
    family:str='round'
    tile_width:float=.1071
    tile_height:float=.0824
    tile_gap:float=.00028
    tile_thickness:float=.026
    damp_ratio:float=1.
    head_guard:float=0.
    head_min:float=.018
    control_stride:int=1
    model_mass:float=0.

def baseline(trace='h_002'):
    p=Path(trace)
    if not p.is_file():p=GAIT/'outputs'/(trace+'.json')
    h=json.loads(p.read_text(encoding='utf8'))
    return Scene(**h['scene']),Walk(**h['gait']),Gains(**h['gains']),Pad(**h.get('pad',dict(count=7)))

def pad_xml(sc,opt):
    xml=build_xml(sc)
    if opt.count==7:return xml
    if opt.family=='round' and opt.count!=9:raise ValueError('Expected a seven- or nine-element round palm.')
    root=ET.fromstring(xml)
    con=root.find('contact')
    for p in list(con):
        if '_pad_' in p.get('geom1','') or '_pad_' in p.get('geom2',''):con.remove(p)
    for side in SIDES:
        wrist=root.find(".//body[@name='"+side+"_wrist_yaw_link']")
        for q in list(wrist.findall('geom')):
            if '_pad_' in q.get('name',''):wrist.remove(q)
        if opt.family=='tile':
            from tile_geometry import add_tiles
            add_tiles(wrist,con,side,opt,sc)
            continue
        for j,(y,z) in enumerate(itertools.product((-opt.y,0.,opt.y),(-opt.z,0.,opt.z))):
            name=side+'_pad_'+str(j)
            r=opt.radius
            R=sc.R+r if opt.exact else sc.R
            x=.105-r+R-math.sqrt(R*R-y*y-z*z)
            x+=opt.gap_bias*(y*y+z*z)/(opt.y*opt.y+opt.z*opt.z)
            ET.SubElement(wrist,'geom',name=name,type='sphere',size=str(r),pos=vec([x,y,z]),
                          contype='16',conaffinity='2',mass='0',rgba='.13 .57 .56 1')
            ET.SubElement(con,'pair',name=name+'_ball',geom1=name,geom2='ball',
                          condim='3',friction=vec([sc.mu_palm]*2),solref=vec([sc.pad_tau,1]),
                          solimp=opt.solimp)
    return ET.tostring(root,encoding='unicode')

def model(sc,opt):return mj.MjModel.from_xml_string(pad_xml(sc,opt))

class Hands(Walker):
    def __init__(self,g,sc,opt):
        super().__init__(g,sc)
        self.opt=opt
    def at(self,t):
        data=super().at(t)
        opt=self.opt
        if opt.rise or opt.retract or opt.end or opt.force_delay:
            g=self.g
            u=clock(t-g.start,g.ramp)
            if g.stop_cycle:u-=clock(t-g.start-2*g.step_t*g.stop_cycle,g.ramp)
            p=((u-g.phase_delay)/(2*g.step_t)+np.array([0.,.5]))%1.
            swing=.5*(g.step_t-g.hand_ds)/(2*g.step_t)
            a=np.clip((p-.75)/swing,-1.,1.)
            # Offset the nominal cubic hump without changing endpoints.
            bump=(1-a*a)**3
            rel=opt.rise*bump+opt.retract*bump*a+opt.end*(np.maximum(0.,1.-((p-.865)/.12)**2)**3)
            data[4][:]-=data[5][:,:,0]*rel[:,None]
            if opt.force_delay:
                data[7][:]=super().at(t-opt.force_delay)[7]
        return data

def longest(mask):
    d=np.diff(np.r_[False,mask,False].astype(int))
    return np.max(np.flatnonzero(d==-1)-np.flatnonzero(d==1),initial=0)

def totals(raw,sc,g,opt):
    n=raw['pad_N']
    pos=raw['pad_pos']
    N=n.sum(axis=-1)
    W=n/np.maximum(N[...,None],1e-9)
    cop=(pos*W[...,None]).sum(axis=2)
    off=pos-cop[:,:,None,:]
    cov=(W[...,None]*off).swapaxes(-1,-2)@off
    s=1000*np.sqrt(np.maximum(0.,np.linalg.eigvalsh(cov)))
    triple=(W>=.1).sum(axis=-1)>=3
    wide=(s[...,0]>=6)&triple
    firm=(s[...,0]>=8.)&(s[...,1]>=10.)&triple
    central=(abs(cop[...,0])<=.019)&(abs(cop[...,1])<=.0135)
    loaded=N>15.
    expected=raw['w_hand']
    handoff=(expected>1e-6)&(expected<1.-1e-6)
    swing=expected<=1e-6
    duration=len(N)*sc.dt
    ref=raw['qpos']
    y=ref[:,37];x=ref[:,36]-ref[0,36]
    peak_v=abs(raw['qvel'][:,6:35]).max()
    value=lambda x:float(x)
    mean=lambda x:value(np.mean(x)) if np.size(x) else 0.
    pct=lambda x:100.*mean(x)
    wt=lambda x:float(np.sum(x*N)/max(1.,N.sum()))
    steady=(raw['t']>2.)&(raw['t']<min(duration,g.start+g.ramp*.5+g.stop_cycle*2*g.step_t-.3 if g.stop_cycle else 1e6))
    def subset(a,mask):
        return float((N[mask]*a[mask]).sum()/max(1.,N[mask].sum()))
    angle=raw['angle']
    slip=raw['slip']
    both=(N>10.).sum(axis=1)
    force=N.sum(axis=1)
    tilted=angle>=2.
    return dict(duration=duration,progress=value(x[-1]),ymax=value(abs(y).max()),
        dx_back=value(np.max(np.maximum.accumulate(x)-x)),end_speed=value(np.max(abs(raw['qvel'][-round(.5/sc.dt):,35]))),
        zmin=value(np.min(ref[:,2])),peak_joint=value(peak_v),gap_ms=1000*sc.dt*int(longest(both==0)),gap_pct=pct(both==0),
        overlap_pct=pct(both==2),load_min=value(force.min()),max_N=value(N.max()),max_pad_N=value(n.max()),
        p95_N=value(np.percentile(N,95)),swing_N=value(np.max(N[swing],initial=0.)),
        swing_Ns=value(N[swing].sum()*sc.dt),wide_pct=100*wt(wide),wide8_pct=100*wt(firm),wide_time_pct=pct(firm[loaded]),
        wide8_running_pct=100*subset(firm,steady),single_pct=100*wt(W.max(axis=2)>.8),
        centered_pct=100*wt(central),neff=wt(1/np.maximum(1e-9,(W*W).sum(axis=-1))),
        weighted_deg=wt(angle),tilted_pct=100*wt(tilted),slip=wt(slip),running_slip=subset(slip,steady),
        slip_peak=value(slip[loaded].max(initial=0.)),depth_mm=1000*value(raw['depth'][:,1].max()),
        other_N=value(raw['bad'].max()),joint_margin=value(raw['margin'].min()),max_arm_Nm=value(raw['arm_Nm'].max()),
        max_wrist_Nm=value(raw['wrist_Nm'].max()),sat_pct=pct(raw['sat']>0.),
        left_share_pct=100*value(N[:,0].sum()/max(1.,N.sum())),acc_hand=value(raw['acc_hand'].max(initial=0.)),
        roll_err=value(x[-1]-sc.dt*sc.R*raw['bwy'].sum()))

def config(sc,g,k,opt):
    return dict(scene=asdict(sc),gait=asdict(g),gains=asdict(k),pad=asdict(opt),version=mj.__version__)

def run(sc,g,k,opt,duration=5.,name=None,m=None,ctlcls=Controller,reference=Hands,trace=False):
    if m is None:m=model(sc,opt)
    assert (m.nq,m.nv,m.nu)==(43,41,29)
    planned=replace(sc,mass=opt.model_mass) if opt.model_mass>0. else sc
    ref=reference(g,planned,opt)
    ctl=ctlcls(m,planned,g,k,ref)
    d=ctl.init()
    ids=np.array([m.site(s+'_palm').id for s in SIDES])
    ball=m.geom('ball').id
    floor=m.geom('floor').id
    feet={m.geom(s+'_foot').id:i for i,s in enumerate(SIDES)}
    pad={m.geom(f'{side}_pad_{j}').id:(i,j) for i,side in enumerate(SIDES) for j in range(opt.count)}
    ids_wr=[m.site_bodyid[i] for i in ids]
    arm_indices=np.r_[21:26,28:33]
    wrist_indices=np.array([26,27,33,34])
    # Arrays hold state before integration. Apply mj_step once per record.
    n=round(duration/sc.dt)
    scalar='t bad margin arm_Nm wrist_Nm sat bwy acc_hand'.split()
    z={f:np.empty(n) for f in scalar}
    for key,shape in dict(qpos=43,qvel=41,ctrl=29,w_hand=2,w_foot=2,F=(4,3),pad_N=(2,opt.count),
            pad_pos=(2,opt.count,2),slip=2,depth=3,angle=2,site_xyz=(2,3),site_axis=(2,3),tau=29).items():
        z[key]=np.zeros((n,shape) if isinstance(shape,int) else (n,*shape))
    cf=np.zeros(6)
    JP=np.zeros((3,m.nv))
    bbody=m.geom_bodyid[ball]
    qmin,qmax=m.jnt_range[1:30].T
    for i in range(n):
        t=i*sc.dt
        mj.mj_forward(m,d)
        if i%opt.control_stride==0:d.ctrl[:]=ctl.action(d,t)
        z['t'][i]=t
        z['qpos'][i]=d.qpos
        z['qvel'][i]=d.qvel
        z['ctrl'][i]=d.ctrl
        z['w_hand'][i]=ctl.log['w_hand']
        z['w_foot'][i]=ctl.log['w_foot']
        R=d.site_xmat[ids].reshape(2,3,3)
        p=d.site_xpos[ids]
        z['site_xyz'][i]=p
        z['site_axis'][i]=R[:,:,0]
        rel=d.qpos[36:39]-p
        rel/=np.linalg.norm(rel,axis=1)[:,None]
        z['angle'][i]=np.rad2deg(np.arccos(np.clip(np.einsum('ij,ij->i',R[:,:,0],rel),-1.,1.)))
        z['bwy'][i]=d.xmat[bbody].reshape(3,3)[1]@d.qvel[38:41]
        z['margin'][i]=np.minimum(d.qpos[7:36]-qmin,qmax-d.qpos[7:36]).min()
        assert not d.qfrc_applied.any() and not d.xfrc_applied.any()
        mj.mj_step(m,d)
        z['tau'][i]=d.qfrc_actuator[6:35]
        z['arm_Nm'][i]=aa=abs(d.qfrc_actuator[arm_indices]).max()
        z['wrist_Nm'][i]=aw=abs(d.qfrc_actuator[wrist_indices]).max()
        z['sat'][i]=float((aw>=4.9999) or (aa>=24.9999))
        z['acc_hand'][i]=abs(d.qacc[21:35]).max()
        z['bad'][i]=0.
        # MuJoCo retains transforms, contacts and solved forces at qpos(t)
        # on return from mj_step. Use qvel(t) for power/slip, never qvel(t+dt).
        for ci,c in enumerate(d.contact):
            a,b=int(c.geom1),int(c.geom2)
            mj.mj_contactForce(m,d,ci,cf)
            if cf[0]<1e-8:continue
            if ball in (a,b):
                if floor in (a,b):
                    z['depth'][i,0]=max(-c.dist,z['depth'][i,0])
                    continue
                geom=b if ball==a else a
                if geom not in pad:
                    z['bad'][i]+=cf[0]
                    continue
                h,j=pad[geom]
                z['pad_N'][i,h,j]+=cf[0]
                z['pad_pos'][i,h,j]=(c.pos-p[h])@R[h,:,1:]
                z['F'][i,h+2]+=(1. if a==ball else -1.)*(cf[:3]@c.frame.reshape(3,3))
                z['depth'][i,1]=max(-c.dist,z['depth'][i,1])
                mj.mj_jac(m,d,JP,None,c.pos,ids_wr[h])
                vel=JP@z['qvel'][i]
                mj.mj_jac(m,d,JP,None,c.pos,bbody)
                vr=vel-JP@z['qvel'][i]
                z['slip'][i,h]+=cf[0]*np.linalg.norm(c.frame.reshape(3,3)[1:]@vr)
            elif floor in (a,b) and (a in feet or b in feet):
                foot=b if a==floor else a
                z['F'][i,feet[foot]]+=(1. if a==floor else -1.)*(cf[:3]@c.frame.reshape(3,3))
                z['depth'][i,2]=max(-c.dist,z['depth'][i,2])
            else:z['bad'][i]+=cf[0]
        z['slip'][i]/=np.maximum(1.e-9,z['pad_N'][i].sum(axis=1))
        if d.qpos[2]<.48 or abs(d.qpos[1])>.26 or not np.isfinite(d.qpos).all():break
    z={q:a[:i+1] for q,a in z.items()}
    stats=totals(z,sc,g,opt)
    if name is not None:
        cfg=dict(**config(sc,g,k,opt),stats=stats)
        np.savez_compressed(OUT/(name+'.npz'),**z,meta=json.dumps(cfg))
        (OUT/(name+'.json')).write_text(json.dumps(cfg,indent=2),encoding='utf8')
    return (stats,z,d) if trace else stats

def describe(label,r):
    return (f"{label:12} t={r['duration']:.2f} x={r['progress']:.3f} y={r['ymax']:.3f} "
            f"gap={r['gap_ms']:3.0f}ms peak={r['max_N']:3.0f} swing={r['swing_N']:3.0f} "
            f"wide={r['wide8_running_pct']:.2f} slip={r['running_slip']:.4f} "
            f"v={r['peak_joint']:4.1f} q={r['joint_margin']:.3f}")

def grids(tag):
    sc,g,k,opt=baseline()
    if tag=='early':
        for n,ds,follow in itertools.product((7,9),(.17,.12,.09),(.0,1.)):
            yield f'p{n}_d{int(ds*100)}_f{int(follow)}',sc,replace(g,hand_ds=ds),replace(k,follow=follow),Pad(count=n)
    if tag=='flight':
        for n,ds,h,follow in itertools.product((9,),(.14,.10),(.02,.035,.05),(.5,1.)):
            yield f'd{int(ds*100)}h{int(h*1000)}f{int(follow*10)}',sc,replace(g,hand_ds=ds,hand_clear=h),replace(k,follow=follow),Pad(count=n)
    if tag=='validate':
        yield 'gait_seed',sc,g,k,opt

def grid(tag,duration=4.,save=False):
    t0=time.perf_counter()
    rows=[]
    last=None
    for name,sc,g,k,opt in grids(tag):
        key=(sc,opt.count,opt.exact,opt.solimp,opt.gap_bias)
        if key!=last:
            m=model(sc,opt);last=key
        r=run(sc,g,k,opt,duration,name=name if save else None,m=m)
        print(f'[{time.perf_counter()-t0:.1f}] '+describe(name,r),flush=True)
        rows.append(dict(name=name,**r))
        with (OUT/f'walk_{tag}.csv').open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('--duration',type=float,default=4.)
    ap.add_argument('--save',action='store_true')
    grid(**vars(ap.parse_args()))
