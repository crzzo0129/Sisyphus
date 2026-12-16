"""Causal tests of a finite forward reach when the boulder coasts on the deck.

No model edits. Adapt only hand tracking references, using the error in the
expected boulder center. Independent full restarts remain mandatory.
"""
from loadline import *

@dataclass(frozen=True)
class Reach:
    start:float=.775
    duration:float=.088
    cap_m:float=.026
    width_m:float=.008
    position:float=1.
    velocity:float=0.
    load_taper_m:float=0.
    use_both:bool=True

def proposals():
    a=Reach()
    return [a,replace(a,cap_m=.035),replace(a,cap_m=.015),
        replace(a,position=.55),replace(a,position=2.8),
        replace(a,position=1.4,velocity=.6),replace(a,use_both=False),
        replace(a,velocity=.78,load_taper_m=.025),replace(a,cap_m=.016,load_taper_m=.020),
        replace(a,cap_m=.04,load_taper_m=.015),replace(a,position=0.),
        replace(a,cap_m=.020,load_taper_m=.020),replace(a,cap_m=.023,load_taper_m=.022),
        replace(a,cap_m=.020,load_taper_m=.020,velocity=.36),
        replace(a,cap_m=.030,load_taper_m=.020),replace(a,cap_m=.025,load_taper_m=.028)]

class LimitReach:
    def __init__(self,sim):
        self.sim=sim
        self.opt=Reach()
        self.sample=sim.ref.sample
        sim.ref.sample=self.target
    def target(self,t):
        sim=self.sim;r=self.opt
        x,v,a=self.sample(t)
        h=phase_blend(sim.ref.flat-r.start-.5*r.duration,r.duration)
        if h<=0.:return x,v,a
        e=sim.est.qpos[36]-x[2][0]-r.cap_m
        if e<=-r.width_m:return x,v,a
        g=min(1.,(e+r.width_m)/max(1.e-9,2.*r.width_m))
        # Gaussian-free C1 positive-part approximation and its derivative.
        dx=e if e>=r.width_m else (e+r.width_m)**2/(4.*r.width_m)
        mask=np.ones(2) if r.use_both else (x[-1]>1.e-6).astype(float)
        x[4][:,0]-=r.position*h*dx*mask
        v[4][:,0]-=r.velocity*h*g*(sim.est.qvel[35]-v[2][0])*mask
        if r.load_taper_m:
            x[-1][:]*=1.-h*phase_blend(e-.5*r.load_taper_m,r.load_taper_m)
        return x,v,a

def scene_from(meta,landing=None,cycles=None):
    p=Crossing(**meta['crossing'])
    if cycles is not None:p=replace(p,horizon=.76*(cycles-.25))
    opt=Load(**meta['payload_design']) if meta.get('payload_design') else None
    sim=prepare(p,adjust=adjust_design(opt) if opt else None)
    end=variants('elbow')[landing] if landing is not None else Finish(**meta['finish'])
    land=Landing(sim);land.change(end)
    arm=ReturnArms(sim,land);rec=poses()[11];arm.change(rec)
    return sim,p,LimitReach(sim),land,arm,dict(payload_design=asdict(opt) if opt else None,
        finish=asdict(end),recovery=asdict(rec))

def test(name,meta_index,presets,begin=55.,end=None,landing=None,cycles=None):
    meta=json.loads((OUT/(meta_index+'.json')).read_text(encoding='utf8'))
    sim,p,reach,land,arm,extra=scene_from(meta,landing,cycles)
    m=sim.m;dt=sim.scene.dt
    x=np.load(OUT/(meta_index+'.npz'));i0=round(begin/dt);i1=round((end or sim.ref.end)/dt)
    q=x['qpos'][i0];v=x['qvel'][i0];u=x['ctrl'][i0-1]
    settings0=list(sim.upper_changes)
    with (OUT/(name+'.jsonl')).open('x',encoding='utf8') as report_stream:
        for ix in presets:
            opt=proposals()[ix]
            sim.upper_changes=list(settings0)
            sim.k=replace(sim.k0);sim.ctl.k=sim.k
            arm.change(poses()[11])
            d=sim.d=mj.MjData(m);d.time=begin;d.qpos[:]=q;d.qvel[:]=v;d.ctrl[:]=u
            reach.opt=opt
            mj.mj_forward(m,d)
            seq=[]
            for i in range(i0,i1):
                t=i*dt
                mj.mj_forward(m,d);d.ctrl[:]=sim.action(t);mj.mj_forward(m,d)
                if i==i0:assert sim.ref.flat<=opt.start,(sim.ref.flat,opt.start)
                pad=np.zeros((2,9));sole=np.zeros((2,2))
                *_,bad=contact_metrics(m,d,pad,sim.labels,sim.sites,sole)
                margin=np.minimum(d.qpos[7:36]-m.jnt_range[1:30,0],m.jnt_range[1:30,1]-d.qpos[7:36])
                hand=pad.sum(axis=1)
                seq.append((t,sim.ref.flat,hand.max(),sole[:,0].sum(),sum(x[1] for x in bad),margin.min(),
                           d.qpos[1],d.qpos[37],d.qpos[36]-d.qpos[0],sim.est.qpos[36]-sim.ctl.log['bref'][0],
                           np.linalg.norm(d.qvel[:3]),np.linalg.norm(d.qvel[35:38]),sim.ctl.log['viol']))
                mj.mj_step(m,d)
                if abs(d.qpos[1])>.24 or sim.ref.local(d.qpos[:3])[2]<.45:break
            a=np.array(seq)
            row=dict(source=meta_index,screen=True,index=ix,start=float(a[0,0]),end=float(a[-1,0]+dt),
                     flat=[float(a[0,1]),float(a[-1,1])],option=asdict(opt),landing=landing,cycles=cycles,
                     last_hand=float(a[-250:,2].max()),min_foot=float(a[:,3].min()),unexpected=float(a[:,4].max()),
                     margin=float(a[:,5].min()),max_y=float(abs(a[:,7]).max()),
                     largest_lead=float(a[:,9].max()),base=float(a[-250:,10].max()),
                     ball=float(a[-250:,11].max()),viol=float(a[:,12].max()))
            np.savez_compressed(OUT/f'{name}_{ix:02d}.npz',screen=a)
            report_stream.write(json.dumps(row)+'\n');report_stream.flush()
            print(ix,*[round(row[k],4) for k in ('end','min_foot','unexpected','margin','max_y','largest_lead','base','ball')],flush=True)

def generate(name,meta,option,landing=None,cycles=None):
    if (OUT/(name+'.npz')).exists():raise FileExistsError(name)
    sim,p,reach,land,arm,extra=scene_from(meta,landing,cycles)
    reach.opt=option
    data=sim.run()
    report=save(name,p,sim,data)
    report.update(extra,reach=asdict(option))
    (OUT/(name+'.json')).write_text(json.dumps(report,indent=2),encoding='utf8')

def heavier_reference():
    from run_crest import selected
    p,j,_=selected('17b')
    meta=dict(crossing=asdict(replace(p,mass=32.)),finish=asdict(variants('elbow')[j]),
              payload_design=asdict(settings()[4]))
    return meta,proposals()[7]

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('source')
    p.add_argument('--indices',type=int,nargs='+',default=[0])
    p.add_argument('--landing',type=int);p.add_argument('--cycles',type=int)
    p.add_argument('--screen',action='store_true');p.add_argument('--begin',type=float,default=55.);p.add_argument('--stop',type=float)
    a=p.parse_args()
    if a.source=='32b':
        if a.screen:raise ValueError('Screening requires a raw time history.')
        meta,policy=heavier_reference()
        generate(a.tag,meta,policy)
    elif a.screen:test(a.tag,a.source,a.indices,a.begin,a.stop,a.landing,a.cycles)
    else:
        if len(a.indices)!=1:raise ValueError('Specify one configuration for each full run.')
        data=json.loads((OUT/(a.source+'.json')).read_text(encoding='utf8'))
        generate(a.tag,data,proposals()[a.indices[0]],a.landing,a.cycles)
