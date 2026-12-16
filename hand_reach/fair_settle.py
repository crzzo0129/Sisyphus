"""Countercheck the lowest-cap hand trials that reached the goal but drifted.

Restart each stop-only refinement from a common integrated state. The original
saturated near12 controller must first reproduce its measured tail until the
recorded end, including early cutoff. Any accepted result is then run from the
common load cue with both roles and included in the ordinary ledger and audit.
"""
from dataclasses import replace,asdict
import argparse
import fair_push as F
from fair_hold import Stop,FinalBox
from fair_carry import current
from fair_parking import Screen,ART
from fair_summary import write_csv

LEAD=4324
CUT=42.10
def options():
    prior=asdict(current()['near12'])
    # At physical limits <= 7 Nm the virtual ceiling never activates.
    assert prior.pop('virtual_Nm')==7.
    base=Stop(**prior)
    ref=replace(base,begin=42.18,length=.54)
    def box(b,x):return FinalBox(**asdict(b),hold_box_Nm=x)
    return base,dict(
        early=ref,
        widen=box(ref,23.5),
        limit18=box(ref,17.86),
        limit10=box(ref,9.40),
        limit6=box(ref,6.),
        latewide=box(base,23.5),
        late10=box(base,9.40),
        symmetric=replace(ref,mix_force=1.,mix_pose=1.),
        steer=replace(ref,stop_bias=10.,feedback=5.,wy=7.),
        steerwide=box(replace(ref,stop_bias=10.,feedback=5.,wy=7.),23.5),
        soft=replace(ref,kd_leg=.7,kd_waist=1.1,kd_arm=.7),
        strong=replace(ref,kd_leg=2.5,kd_waist=3.,kd_arm=2.5))

def run(cap,rerun,skip):
    assert cap in (6,7)
    ART.mkdir(exist_ok=True)
    dest=ART/('settle_d4324_c%02d'%cap)
    baseline,menu=options()
    tester=Screen(LEAD,cap,'near12',baseline,CUT)
    assert tester.base['state_hash']==tester.entry['state_hash']
    assert tester.entry['heights']['500']['arrival_clean']
    records=[tester.base]
    spec={tag:asdict(obj) for tag,obj in menu.items()}
    if skip and dest.with_suffix('.json').is_file():
        old=F.read(dest.with_suffix('.json'))
        assert old['settings']==spec and old['rows'][0]==tester.base
        records=old['rows']
    for tag,config in menu.items():
        if any(k['policy']==tag for k in records):continue
        entry,_=tester.try_one(tag,config)
        records.append(entry)
        result=dict(cut_s=CUT,baseline=asdict(baseline),settings=spec,
            baseline_errors=tester.control_error,source=tester.origin.stem,
            rows=records,prewalk_error=max(tester.audit['errors']))
        F.dump(dest.with_suffix('.json'),result)
        write_csv(dest.with_suffix('.csv'),records)
    qualified=[r for r in records[1:] if r['strict']]
    if not qualified:
        print('No strictly qualified stop at',cap,flush=True)
        return
    best=min(qualified,key=lambda r:r['score'])
    name=best['policy'];key='settle_'+name
    print(cap,len(qualified),'best stopping profile',key,'ratio',best['score'],flush=True)
    if rerun:
        pair=F.World().run(key,menu[name],LEAD,cap,F.MODES,skip)
        assert pair['branches']['hands']['state_hash']==best['state_hash']
    elif F.path(key,LEAD,cap).is_file():
        source=F.read(F.path(key,LEAD,cap))
        assert source['branches']['hands']['state_hash']==best['state_hash']
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--caps',nargs='+',type=int,choices=[6,7],default=[6,7])
    ap.add_argument('--rerun-best',action='store_true')
    ap.add_argument('--skip-existing',action='store_true')
    a=ap.parse_args()
    for c in a.caps:run(c,a.rerun_best,a.skip_existing)
