"""Replay the frozen common-state forecast experiment from its small recipe.

This file reads named scalar controller parameters, not stored trajectories.
The recipe is deliberately plain JSON. Unknown policy keys are rejected by
the dataclass constructor. Scope the sweep with --caps, --leads or --policies.
"""
import argparse,json
from pathlib import Path
from dataclasses import asdict
import fair_push as F
from fair_custom import Advanced
from fair_hold import Stop,FinalBox
from fair_carry import Ceiling,Retain

BASE=Path(__file__).resolve().parent
NAME='known_limit_menu.json'
def make(spec):
    if 'virtual_Nm' in spec and 'hold_box_Nm' in spec:return Retain(**spec)
    ty=Ceiling if 'virtual_Nm' in spec else FinalBox if 'hold_box_Nm' in spec else Stop if 'mix_force' in spec else Advanced if 'prep_s' in spec else F.Policy
    return ty(**spec)
def source():
    choices=[BASE/s/NAME for s in ('recipes','study_recipes','outputs/fair')]
    for p in choices:
        if p.is_file():return F.read(p)
    raise FileNotFoundError(NAME)

def freeze():
    policies={};cases=[]
    for p in sorted(F.ROOT.glob('*_d????_c??.json')):
        raw=F.read(p)
        assert raw['shared_state_sha256']==F.SHARED
        tag=raw['policy']
        assert tag.replace('_','').isalnum() and tag.isascii()
        assert raw['parameters']==policies.setdefault(tag,raw['parameters'])
        assert asdict(make(policies[tag]))==policies[tag]
        pair=list(raw['branches'])
        assert set(pair)==set(F.MODES),(p.name,pair)
        cases.append([raw['lead_ms'],raw['cap_Nm'],tag])
    if not cases:raise ValueError('No complete sweeps')
    recipe=dict(shared_state=F.SHARED,gate_s=F.GATE,dt_s=F.DT,end_s=F.DURATION,hold_s=F.HOLD,
        stop_cycle=F.STOP,height_mm=list(F.HEIGHTS),plant_recipe=list(F.C.DEFAULTS),
        order=['lead_ms','cap_Nm','policy'],modes=list(F.MODES),policies=policies,cases=sorted(cases))
    F.dump(F.ROOT/NAME,recipe)
    print('Saved',len(cases),'paired conditions',len(policies),'policies')
    return recipe

def select(args,rec):
    assert rec['shared_state']==F.SHARED and rec['gate_s']==F.GATE and rec['end_s']==F.DURATION
    assert rec['dt_s']==F.DT and rec['stop_cycle']==F.STOP and rec['hold_s']==F.HOLD
    assert rec['height_mm']==list(F.HEIGHTS) and rec['plant_recipe']==list(F.C.DEFAULTS)
    assert rec['modes']==list(F.MODES)
    seen=set()
    for ms,cap,tag in rec['cases']:
        if args.caps and cap not in args.caps:continue
        if args.leads and ms not in args.leads:continue
        if args.policies and tag not in args.policies:continue
        if not tag.isascii() or not tag.replace('_','').isalnum():raise ValueError(tag)
        assert int(ms)==ms and int(cap)==cap and 0<=ms<=8000 and 3<=cap<=25 and ms%2==0
        key=(ms,cap,tag)
        if key in seen:raise ValueError(key)
        seen.add(key)
        yield ms,cap,tag,make(rec['policies'][tag])
    if not seen:raise ValueError('No matching pairs')

def report(rec,partial,do_pressure,draw):
    if not partial:
        expected={F.path(tag,ms,cap).name for ms,cap,tag in rec['cases']}
        found={p.name for p in F.ROOT.glob('*_d????_c??.json')}
        if found!=expected:raise RuntimeError(('Check missing/extra pairs before a final report',expected-found,found-expected))
        for ms,cap,tag in rec['cases']:
            obj=F.read(F.path(tag,ms,cap))
            assert obj['parameters']==rec['policies'][tag] and set(obj['branches'])==set(F.MODES)
    import fair_verify,fair_summary,fair_cost
    fair_verify.main(partial)
    fair_summary.build(partial)
    fair_cost.run(partial)
    if do_pressure:
        import fair_contact
        fair_contact.run(False,partial,True)
    if not partial:
        import fair_events,fair_balance,fair_panel,fair_forecast,fair_envelope,fair_stance,fair_retain
        fair_events.build();fair_balance.main();fair_panel.main();fair_forecast.main();fair_envelope.main();fair_stance.main();fair_retain.summary()
    if draw:
        import fair_plot
        fair_plot.plot(partial)
        if not partial:
            import fair_trace,fair_timing
            fair_trace.graph(False);fair_timing.graph()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('op',choices=('list','sweep','audit','report','all','freeze'))
    ap.add_argument('--caps',type=int,nargs='+');ap.add_argument('--leads',type=int,nargs='+')
    ap.add_argument('--policies',nargs='+')
    ap.add_argument('--skip-existing',action='store_true')
    ap.add_argument('--pressure',action='store_true');ap.add_argument('--draw',action='store_true')
    ap.add_argument('--partial',action='store_true')
    a=ap.parse_args()
    if a.op=='freeze':freeze();return
    rec=source();cases=list(select(a,rec))
    print('Selected',len(cases),'pairs, both modes, physical ramp from 12 to 15 degrees',flush=True)
    if a.op=='list':
        for ms,cap,tag,_ in cases:print(ms,cap,tag)
        return
    if a.op in ('sweep','all'):
        if not (F.C.OUTCAP/'common25.npz').is_file():F.C.make_seed()
        w=F.World()
        for ms,cap,tag,p in cases:w.run(tag,p,ms,cap,F.MODES,a.skip_existing)
    if a.op in ('audit','all'):F.audit('*',a.skip_existing)
    if a.op in ('report','all'):report(rec,a.partial,a.pressure,a.draw)
if __name__=='__main__':main()
