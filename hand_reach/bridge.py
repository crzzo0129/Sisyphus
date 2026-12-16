"""Hybrid walking/brace simulation, with a single full physical model."""
from bridge_ref import *
from bridge_seed import verify_state
from bridge_wbc import BridgeController
from collections import Counter

def forces(m,d,labels,contacts):
    # Entries are normal forces only, not forces parallel to the slope.
    raw=np.zeros(7)
    f=np.empty(6)
    for j,c in enumerate(d.contact):
        mj.mj_contactForce(m,d,j,f)
        if f[0]<1e-6:continue
        a,b=labels[c.geom1],labels[c.geom2]
        ix=6
        if 'ball' in (a,b):
            n=a if b=='ball' else b
            if n=='floor':ix=5
            elif n=='chest_pad':ix=2
            elif '_pad_' in n:ix=int(n.startswith('right'))
        elif 'floor' in (a,b):
            n=a if b=='floor' else b
            if n.endswith('_foot'):ix=3+int(n.startswith('right'))
        raw[ix]+=f[0]
        if ix==6:contacts[a+' '+b]+=1
    return raw

def summarize(name,A,contacts,sc,g,p,why):
    t=A['t'];n=A['N'];q=A['qpos'];v=A['qvel'];b=q[:,36]-g.px-g.bx
    hc=n[:,:3].sum(axis=1)
    chest=n[:,2]
    hands=n[:,:2].sum(axis=1)
    loaded=(chest>25.)&(chest>hands)
    active=np.flatnonzero(chest>2.)
    tail=t>=t[-1]-1.
    at_touch=int(active[0]) if active.size else -1
    return dict(name=name,duration=float(t[-1]+sc.dt),status=why,touch=float(t[at_touch]) if active.size else None,
        pretravel=float(b[at_touch]),travel=float(b[-1]),retreat=float(np.max(np.maximum.accumulate(b)-b)),
        after=float(b[-1]-b[at_touch]),y_max=float(abs(q[:,37]).max()),
        braced=longest(loaded)*float(sc.dt),loading_pct=float(chest[tail].sum()/max(1.,hc[tail].sum())*100.),
        v_end=float(np.max(abs(v[tail,35]))),min_gap=float(A['gap'].min()),end_gap=float(A['gap'][-1]),
        min_contact=float(hc.min()),min_ground=float(n[:,5].min()),min_feet=float(n[:,3:5].sum(axis=1).min()),
        peak_chest=float(chest.max()),peak_hand=float(n[:,:2].max()),peak_total=float(hc.max()),
        other=float(n[:,6].max()),bad=dict(contacts),qmin=float(A['qmargin'].min()),
        v_max=float(abs(v[:,6:35]).max()),max_viol=float(A['qp_viol'].max()),max_eq=float(A['qp_eq'].max()))

def compact(r):
    return ('{name} t={duration:.3f} travel={travel:.3f} y={y_max:.3f} gap={end_gap:.4f} '
        'touch={touch} sustained={braced:.3f} tail={loading_pct:.1f}% '
        'peak={peak_chest:.1f}/{peak_total:.1f} min={min_contact:.2f} other={other:.1f} '
        'q={qmin:.4f} v={v_end:.3f} {status}').format(**r)

def trial(name,p=Transition(),fast=True,report=0,save=False,cases=None):
    sc,g,k,o=getcase() if cases is None else cases
    g=replace(g,stop_cycle=p.stop)
    m=hybrid(sc,o,p)
    original=Safe(m,sc,g,k,Hands(g,sc,o))
    d=original.init()
    gains=replace(k,knee_guard=o.knee_guard,knee_min=o.knee_min,support_N=o.min_N,
        ankle_guard=p.aguard,ankle_margin=p.amargin,wrist_wn=p.wrist_wn,hand_wn=p.hand_wn,follow_pos=p.follow_pos,
        ball_y_weight=p.lateral or k.ball_y_weight,ball=p.ballw or k.ball,base_xyz=p.bodyw or k.base_xyz,
        base_r=p.bodyr or k.base_r,torso=p.waistw or k.torso)
    ref=Approach(m,g,sc,o,p)
    transfer=BridgeController(m,sc,g,gains,ref)
    transfer.qref=original.qref.copy()
    nswitch=round(p.switch/sc.dt)
    start=0
    if fast:
        start=nswitch
        seed=np.load(OUT/'bridge_seed_tmp.npz')
        ix=np.argmin(abs(seed['times']-p.switch))
        assert abs(seed['times'][ix]-p.switch)<1e-7 and np.array_equal(seed['qref'],original.qref)
        verify_state(m,d,seed['states'][ix])
    arr={}
    size=round(p.duration/sc.dt)-start
    for key,n in dict(t=0,qpos=43,qvel=41,ctrl=29,tau=29,N=7,gap=0,gap_ref=0,alpha=0,
        chest_ref=0,qmargin=0,qp_viol=0,qp_eq=0,bref=3,base=3,w_hand=2,w_foot=2,sol=58).items():
        arr[key]=np.zeros((size,n) if n else size,dtype=float)
    names=[m.geom(j).name for j in range(m.ngeom)]
    contacts=Counter()
    why='complete'
    for j in range(size):
        i=j+start;t=i*sc.dt
        ctl=transfer if i>=nswitch else original
        mj.mj_forward(m,d)
        try:
            d.ctrl[:]=ctl.action(d,t)
        except (np.linalg.LinAlgError,RuntimeError) as e:
            why='QP '+repr(e)
            j-=1
            break
        info=ctl.log
        arr['t'][j]=t;arr['qpos'][j]=d.qpos;arr['qvel'][j]=d.qvel;arr['ctrl'][j]=d.ctrl
        for key in ('gap','gap_ref','alpha','chest_ref','bref','base','w_hand','w_foot'):
            if key in info:arr[key][j]=info[key]
        if 'gap' not in info:arr['gap'][j]=capsule(m,d)[2]
        arr['qp_viol'][j]=info['viol'];arr['qp_eq'][j]=info['eq']
        arr['sol'][j,:len(info['sol'])]=info['sol']
        q=d.qpos[7:36]
        errors=np.minimum(q-m.jnt_range[1:30,0],m.jnt_range[1:30,1]-q)
        arr['qmargin'][j]=np.min(errors)
        mj.mj_step(m,d)
        arr['tau'][j]=d.actuator_force
        arr['N'][j]=forces(m,d,names,contacts)
        if report and j%report==0:
            q=arr['qpos'][j];nn=arr['N'][j]
            print('%.3f x=%+.3f e=%+3.0f v=%+.2f y=%+.3f D=%.3f pitch=%.2f+%.2f gap=%+.1f/%+.1f N=%3.0f,%3.0f+%3.0f/%3.0f other=%.1f j%d=%+.3f'%(
                t,q[36]-g.px-g.bx,1000*(q[36]-info['bref'][0]),d.qvel[35],q[37],q[36]-q[0],
                2*math.atan2(q[5],q[3]),q[21],1e3*arr['gap'][j],1e3*arr['gap_ref'][j],
                *nn[:3],arr['chest_ref'][j],nn[6],np.argmin(errors),errors.min()),flush=True)
        if d.qpos[2]<.53 or abs(d.qpos[37])>.20 or errors.min()<-.008 or abs(d.qvel).max()>35:
            why='unstable'
            break
    A={k:x[:j+1] for k,x in arr.items()}
    r=summarize(name,A,contacts,sc,g,p,why)
    print(compact(r),flush=True)
    if save:
        folder=OUT/'transfer'
        folder.mkdir(exist_ok=True)
        path=folder/name
        np.savez_compressed(path.with_suffix('.npz'),**A)
        recipe=dict(scene=asdict(sc),gait=asdict(g),gains=asdict(k),pad=asdict(o),transition=asdict(p),fast=fast,summary=r)
        path.with_suffix('.json').write_text(json.dumps(recipe,ensure_ascii=False,indent=2),encoding='utf8')
        if not fast:path.with_suffix('.xml').write_text(hybrid_xml(sc,o,p),encoding='utf8')
    return A,r

def opts(args):
    fields={k:type(v.default) for k,v in Transition.__dataclass_fields__.items()}
    return Transition(**{k:fields[k](v) for k,v in [s.split('=',1) for s in args]})
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('name')
    cli.add_argument('parameters',nargs='*')
    cli.add_argument('--full',action='store_true')
    cli.add_argument('--report',type=int,default=50)
    cli.add_argument('--skip-save',action='store_true')
    a=cli.parse_args()
    A,r=trial(a.name,opts(a.parameters),not a.full,a.report,not a.skip_save)
    print(r)
