"""Equal-information controller and friction checks around 10 to 13 N m.

No new torque source. Hold the nominal plant and actual control for the
common 24.196 s. At the decision only, a hidden contact perturbation can
change either sole-ground or palm-ball pair friction. The controller's
internal model stays nominal. Every new branch is replayed from measured
position commands. The replay loads a fresh physical model and first
reintegrates the unmodified prefix. Original release ledgers are read only.
"""
from pathlib import Path
from dataclasses import asdict
from collections import Counter
import argparse,hashlib,json
import numpy as np
import fair_push as F
import fair_runner as RUN
import fair_verify as V
import fair_summary as S
import cap_replay as R

C=F.C
BASE=Path(__file__).resolve().parent
ROOT=BASE/'outputs'/'boundary'
PRIOR=BASE/'outputs'/'fair'
LEAD=4324
CAPS=(6,10,11,12,13)
# Frozen before the first 11 or 12 Nm results. The first two control
# templates are not intended to be a search over the repeat set.
MENU=('raised_budget','lean','close','raised','ramp','standard','clip','warn','carry7','retain6')
# Contact perturbations are relative changes, not absolute coefficients.
PROBES={'base':(4324,1.,1.),'early':(4180,1.,1.),'late':(4560,1.,1.),
        'foot_m5':(4324,.95,1.),'foot_p5':(4324,1.05,1.),
        'palm_m5':(4324,1.,.95),'palm_p5':(4324,1.,1.05)}
RULE='Select one nominal policy per posture and limit. First require strict completion, then prefer no command clipping, then least positive joint work to +0.5 m, then lexical name.'
def signature(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf8')).hexdigest()

def book():
    for folder in (BASE/'study_data'/'fair',PRIOR):
        file=folder/'fair_summary.json'
        if file.exists():
            old=F.read(file)
            if old['branch_state']!=F.SHARED or not old['all_replayed']:raise ValueError(file)
            return old
    raise FileNotFoundError('Run fair_runner.py or include the published fair_summary.json')
def grid():
    source=RUN.source()
    assert source['shared_state']==F.SHARED and source['gate_s']==F.GATE
    values={p:source['policies'][p] for p in MENU}
    for p,spec in values.items():assert asdict(RUN.make(spec))==spec
    return dict(caps=list(CAPS),order=list(MENU),params=values,probes={k:list(v) for k,v in PROBES.items()},
        gate=F.GATE,hold=F.HOLD,prefix_sha256=F.SHARED,dt=F.DT,selection=RULE,
        description='Nominal simulated plant up to gate. Unobserved static change in actual pair friction at gate. Both policies know the same later shoulder limit and delay.')

def alias(tag,cap):
    if cap==6 and tag in ('carry7','retain6'):
        return 'late_hold' if tag=='carry7' else 'settle_steerwide'
    return tag
def existing():
    src=book();p=grid()['params'];refs={}
    for tag in MENU:
        for cap in CAPS:
            ref=alias(tag,cap)
            q=[r for r in src['rows'] if r['lead_ms']==LEAD and r['policy']==ref and r['cap_Nm']==cap]
            if not q:continue
            assert set(r['mode'] for r in q)==set(F.MODES) and len(q)==2
            assert all(r['audit_ok'] and r['audit_error']<1.e-7 and r['gate_sha']==F.SHARED for r in q)
            if tag!=ref:
                assert p[tag]['virtual_Nm']>=cap
                assert {k:v for k,v in p[tag].items() if k!='virtual_Nm'}==src['policies'][ref]
            else:assert p[tag]==src['policies'][tag]
            for r in q:refs[cap,tag,r['mode']]=r
    return refs

def coeff(m,condition):
    # Explicitly mutate only the sliding coefficients on the required
    # MuJoCo contact pairs. Geom defaults alone have no effect on these.
    ms,factor,pfactor=PROBES[condition]
    old=m.pair_friction.copy()
    changed=[];foot=[];palm=[]
    for i in range(m.npair):
        names={m.geom(j).name for j in (m.pair_geom1[i],m.pair_geom2[i])}
        if names&{'left_foot','right_foot'} and any(n.startswith(('floor','grade_')) for n in names):
            foot.append(i)
        if 'ball' in names and any('_pad_' in n and n.endswith(tuple('012345678')) for n in names):
            palm.append(i)
    assert (len(foot),len(palm))==(36,18),(len(foot),len(palm))
    for ids,base,f in ((foot,.85,factor),(palm,.28,pfactor)):
        assert all(m.pair_dim[i]==3 for i in ids)
        assert np.allclose(old[ids,:2],base,rtol=0.,atol=1.e-12)
        m.pair_friction[ids,:2]=base*f
        if f!=1:changed+=ids
    mask=np.zeros(old.shape,bool);mask[changed,:2]=True
    assert np.array_equal(old!=m.pair_friction,mask)
    return dict(trigger_s=F.GATE,condition=condition,lead_ms=ms,sole_ground=.85*factor,palm_ball=.28*pfactor,
        changed_pairs=sorted(changed),friction_before=C.digest(old),friction_after=C.digest(m.pair_friction))

def prepare():
    F.ROOT=ROOT;R.OUTCAP=ROOT
    ROOT.mkdir(exist_ok=True,parents=True)
def label(cond,tag):return cond+'__'+tag
def file(cond,cap,tag):return F.path(label(cond,tag),PROBES[cond][0],cap)
def fields(cond,cap,tag,mode):
    return dict(condition=cond,cap_Nm=cap,policy=tag,mode=mode,lead_ms=PROBES[cond][0])

def nominal_replay():
    model=C.mj.MjModel.from_xml_path(str(C.ROOT_OUT/(C.DEFAULTS[1]+'.xml')))
    gm=F.read(C.ROOT_OUT/(C.DEFAULTS[1]+'.json'))
    labels=C.terrain.contact_labels(model,C.terrain.Surface(C.terrain.Grade(**gm['grade'])))
    loc='../caps/common25.npz'
    front,gate,bad,state,why=C.load_prefix(ROOT/loc)
    assert not why and gate['trigger_s']==F.GATE and C.digest(state)==F.SHARED
    d=C.mj.MjData(model);C.physical_cap(model,25)
    d.qpos[:]=front['qpos'][0];d.qvel[:]=front['qvel'][0];d.ctrl[:]=d.qpos[7:36]
    C.mj.mj_forward(model,d)
    replay=R.trace_step(model,d,labels,front,0,25,0)
    actual=C.export(model,d)
    assert np.array_equal(actual,state) and max(replay['errors'])<1.e-7
    return model,labels,{loc:(replay,actual,C.digest(front['qpos']))}
class Trial:
    def __init__(self):
        self.world=F.World()
        self.policies=grid()['params']
        self.sim=self.world.r.m
        self.audit,self.labels,self.cache=nominal_replay()
        self.start=self.sim.pair_friction.copy()
        assert np.array_equal(self.start,self.audit.pair_friction)
        C.verify_state(self.sim,self.world.r.d,self.world.state)
        d=self.world.r.d
        self.qv=np.r_[d.qpos,d.qvel]
    def run(self,condition,cap,tag,modes,skip):
        self.sim.pair_friction[:]=self.start;self.audit.pair_friction[:]=self.start
        plant=coeff(self.sim,condition)
        assert coeff(self.audit,condition)==plant
        lead=PROBES[condition][0]
        dest=file(condition,cap,tag)
        check=ROOT/'checks'/dest.name;cert=ROOT/'cert'/dest.name
        if skip and dest.exists():
            meta=F.read(dest)
            assert meta.get('surface',plant)==plant and meta['parameters']==self.policies[tag]
            if cert.exists() and check.exists() and min(cert.stat().st_mtime,check.stat().st_mtime)>=dest.stat().st_mtime:
                log=F.read(cert)
                assert log['surface']==plant and log['source']==signature(meta)
                if set(modes).issubset(log['verified']) and all(F.trace(dest,m).is_file() for m in modes):
                    return
        print('RUN',condition,cap,tag,*modes,flush=True)
        spec=RUN.make(self.policies[tag])
        info=self.world.run(label(condition,tag),spec,lead,cap,modes,skip)
        info['surface']=plant;info['template']=tag
        F.dump(dest,info)
        R.EVENT_INDEX=round(F.GATE/F.DT)+lead//2
        check=R.check(dest,self.cache,self.audit,self.labels)
        assert check['ok'] and check['branch_state']==F.SHARED
        verified={}
        for mode,row in info['branches'].items():
            report=V.verify(dest,mode,self.world,self.qv)
            assert report['passed']==row['strict']
            verified[mode]=report
        cert.parent.mkdir(exist_ok=True)
        F.dump(cert,dict(surface=plant,source=signature(info),verified=verified))

def custom_record(condition,cap,tag,mode):
    dest=file(condition,cap,tag)
    meta=F.read(dest);cert=F.read(ROOT/'cert'/dest.name)
    check=F.read(ROOT/'checks'/dest.name)
    assert cert['source']==signature(meta) and cert['surface']==meta['surface']
    assert cert['verified'][mode]['integrator_replay_error']<1.e-7
    assert check['ok'] and check['branch_state']==F.SHARED
    assert meta['parameters']==RUN.source()['policies'][tag]
    assert meta['lead_ms']==PROBES[condition][0] and meta['cap_Nm']==cap
    assert meta['template']==tag and meta['surface']['condition']==condition
    r=S.row(dest,meta,mode)
    assert r['audit_ok'] and r['audit_error']<1.e-7
    return r

def screen():
    # Prior branches are explicitly labeled, not new independent runs.
    prior=existing();full=[];winners=[]
    for cap in CAPS:
        for tag in MENU:
            for mode in F.MODES:
                r=prior.get((cap,tag,mode),None)
                if r is None:
                    r=custom_record('base',cap,tag,mode)
                elif (ROOT/'cert'/file('base',cap,tag).name).exists():
                    eq=custom_record('base',cap,tag,mode)
                    assert r['qhash']==eq['qhash'] and r['passed_500']==eq['passed_500']
                    for k in ('clip_steps','software_clip_pre_steps','software_clip_post_steps'):
                        assert r[k]==eq[k]
                row=dict(r)
                row.update(template=tag,condition='base',published_reference=(cap,tag,mode) in prior)
                full.append(row)
    for cap in CAPS:
        for mode in F.MODES:
            menu=[r for r in full if r['mode']==mode and r['cap_Nm']==cap]
            assert len(menu)==len(MENU)
            valid=[r for r in menu if r['passed_500']]
            subset=[r for r in valid if r['no_hard_clip']]
            if not valid:raise ValueError(('No nominal reference',cap,mode))
            pick=lambda items:min(items,key=lambda r:(round(r['all_positive_J_500'],7),r['template']))
            x=pick(subset or valid)
            winners.append(dict(cap_Nm=cap,mode=mode,candidates=len(menu),
                clean35=sum(r['clean_350'] for r in menu),clean50=sum(r['clean_500'] for r in menu),
                strict=len(valid),no_clip=len(subset),no_clip_profiles=' '.join(r['template'] for r in subset),
                least_work=pick(valid)['template'],least_work_J=pick(valid)['all_positive_J_500'],
                frozen=x['template'],source=x['trial'],nominal_qhash=x['qhash'],
                duration_s=x['seconds_500'],J=x['all_positive_J_500'],shoulder=x['shoulder_norm_sq_Nm2s_500'],
                any_post_pct=x['any_post_pct'],foot_N=x['min_foot_N'],upper_N=x['min_upper_N']))
    return full,winners

def unique_write(path,value):
    if path.is_file():
        if F.read(path)!=value:raise FileExistsError('Unexpected change after lock: '+str(path))
    else:F.dump(path,value)
def lock():
    rows,picks=screen()
    setup=grid()
    manifest=dict(grid=setup,nominal=picks)
    h=signature(manifest)
    unique_write(ROOT/'selection.json',dict(**manifest,sha256=h))
    unique_write(ROOT/'grid.json',rows)
    S.write_csv(ROOT/'grid.csv',rows);S.write_csv(ROOT/'selection.csv',picks)
    for x in picks:
        print(x['cap_Nm'],x['mode'],x['strict'],x['no_clip'],x['no_clip_profiles'],x['frozen'],round(x['J'],2),flush=True)
    print('Locked',h,flush=True)
    return picks

def choices():
    config=F.read(ROOT/'selection.json')
    assert config['grid']==grid()
    digest=config.pop('sha256')
    assert signature(config)==digest
    return {(r['cap_Nm'],r['mode']):r['frozen'] for r in config['nominal']}

def jobs(phase,rebuild=False):
    if phase=='screen':
        old={} if rebuild else existing()
        for tag in MENU:
            for cap in (11,12,10,6,13):
                if (cap,tag,'hands') in old:continue
                yield 'base',cap,tag,F.MODES
    else:
        frozen=choices()
        for condition in PROBES:
            if condition=='base':continue
            for cap in CAPS:
                for mode in F.MODES:yield condition,cap,frozen[cap,mode],(mode,)
def dispatch(args):
    settings=grid()
    if args.op=='plan':
        unique_write(ROOT/'plan.json',settings)
        planned=list(jobs('screen',args.rebuild))
        print('Frozen menu',signature(settings),'new pairs',len(planned),flush=True)
        return
    if args.op=='lock':return lock()
    if args.op=='report':return report()
    assert settings==F.read(ROOT/'plan.json')
    queued=list(jobs(args.op,args.rebuild))
    if args.shard:
        shard,n=args.shard
        assert 0<=shard<n
        queued=queued[shard::n]
    if args.caps:queued=[item for item in queued if item[1] in args.caps]
    if args.conditions:queued=[item for item in queued if item[0] in args.conditions]
    if args.policies:queued=[item for item in queued if item[2] in args.policies]
    if not queued:raise ValueError('No selected jobs')
    if args.op=='probe':assert not args.rebuild
    print('Selected',len(queued),'trials,',sum(len(t[3]) for t in queued),'rollouts',flush=True)
    a=Trial()
    for condition,cap,tag,modes in queued:a.run(condition,cap,tag,modes,args.skip_existing)

def report():
    chosen=choices()
    base=F.read(ROOT/'grid.json')
    allrows=[]
    for condition,(ms,f,p) in PROBES.items():
        for cap in CAPS:
            for mode in F.MODES:
                tag=chosen[cap,mode]
                old=next(r for r in base if r['cap_Nm']==cap and r['mode']==mode and r['template']==tag)
                item=old if condition=='base' else custom_record(condition,cap,tag,mode)
                assert item['lead_ms']==ms and item['gate_sha']==F.SHARED
                assert item['audit_ok'] and item['audit_error']<1.e-7
                strict=item['passed_500']
                whole=bool(strict and item['no_hard_clip'])
                out=dict(condition=condition,template=tag,cap_Nm=cap,mode=mode,
                    sole_mu=.85*f,palm_mu=.28*p,lead_ms=ms,
                    clean_350=item['clean_350'],clean_500=item['clean_500'],strict=strict,
                    no_clip_pass=whole,nominal_no_clip=old['no_hard_clip'],
                    J=item['all_positive_J_500'] if strict else None,
                    shoulder=item['shoulder_norm_sq_Nm2s_500'] if strict else None,
                    seconds=item['seconds_500'] if strict else None,
                    work_change_pct=100.*(item['all_positive_J_500']/old['all_positive_J_500']-1.) if strict else None,
                    shoulder_change_pct=100.*(item['shoulder_norm_sq_Nm2s_500']/old['shoulder_norm_sq_Nm2s_500']-1.) if strict else None,
                    duration=item['duration_s'],cause=item['reason'],failures=item['failures'])
                for k in ('trial','gate_sha','qhash','audit_error','raw_peak_after_Nm','peak_after_Nm','any_post_pct',
                          'clipped_after_pct','software_clip_post_pct','software_clip_pre_pct','limit_margin_rad',
                          'min_upper_N','min_foot_N','min_ground_N','elapsed_rollback_mm','max_unintended_N',
                          'abs_y_mm','held_height_mm','peak_height_mm','whole_cruise_chest_pct',
                          'hold_vx_mps','hold_vy_mps','hold_range_x_mm','hold_range_y_mm'):
                    out[k]=item[k]
                allrows.append(out)
    comparisons=[]
    for cond in PROBES:
        for cap in CAPS:
            s=[r for r in allrows if r['condition']==cond and r['cap_Nm']==cap]
            assert len(s)==2 and [r['mode'] for r in s]==list(F.MODES)
            a,b=s
            both=bool(a['strict'] and b['strict'])
            out=dict(cap_Nm=cap,condition=cond,lead_ms=a['lead_ms'],sole_mu=a['sole_mu'],palm_mu=a['palm_mu'],
                hands=a['template'],hybrid=b['template'],both_strict=both,
                hands_strict=a['strict'],hybrid_strict=b['strict'],hands_no_clip=a['no_clip_pass'],hybrid_no_clip=b['no_clip_pass'])
            for key in ('J','shoulder','seconds'):
                out[key+'_hands']=a[key];out[key+'_hybrid']=b[key]
                out[key+'_change_pct']=100.*(b[key]/a[key]-1.) if both else None
            comparisons.append(out)
    summary=[]
    for cap in CAPS:
        for mode in F.MODES:
            for name,conditions in (('timing',('early','late')),('feet',('foot_m5','foot_p5')),
                                    ('palms',('palm_m5','palm_p5')),('all',tuple(PROBES)[1:])):
                s=[r for r in allrows if r['mode']==mode and r['condition'] in conditions and r['cap_Nm']==cap]
                assert len(s)==len(conditions)
                count=lambda k:sum(int(r[k]) for r in s)
                summary.append(dict(cap_Nm=cap,mode=mode,template=chosen[cap,mode],group=name,n=len(s),
                    clean35=count('clean_350'),clean50=count('clean_500'),strict=count('strict'),no_clip=count('no_clip_pass'),
                    failed=' '.join(r['condition'] for r in s if not r['strict'])))
    S.write_csv(ROOT/'sensitivity.csv',allrows)
    S.write_csv(ROOT/'counts.csv',summary);S.write_csv(ROOT/'pairs.csv',comparisons)
    F.dump(ROOT/'sensitivity.json',dict(plan=F.read(ROOT/'selection.json'),rows=allrows,counts=summary,
           pairs=comparisons,description='Only strictly completed pairs compare work. Changed friction is applied at the common branch in the physical engine.'))
    for r in summary:
        if r['group']=='all':print(r)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('op',choices=('plan','screen','lock','probe','report'))
    ap.add_argument('--caps',nargs='+',type=int,choices=CAPS)
    ap.add_argument('--conditions',nargs='+',choices=tuple(PROBES))
    ap.add_argument('--policies',nargs='+',choices=MENU)
    ap.add_argument('--shard',type=int,nargs=2,metavar=('INDEX','COUNT'))
    ap.add_argument('--skip-existing',action='store_true')
    ap.add_argument('--rebuild',action='store_true',help='Also replay simulations equivalent to previously published controls.')
    args=ap.parse_args()
    prepare();dispatch(args)
if __name__=='__main__':main()
