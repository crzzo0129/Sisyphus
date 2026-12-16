"""Diagnose failed fixed-profile tests without discarding them.

Among the *other* shoulder limits evaluated in the exact same perturbation,
find previously successful command sequences which stay strictly below both
physical limits after the declared event. Keep software and hardware clips
separate. For each proposed substitution, actually integrate the commands
again with the same perturbation but the target limit. No reset within a
branch and no policy change after observing a failure. This is a retrospective
upper bound for these traces, not an online recovery controller.
"""
import numpy as np
import boundary as B
from fair_summary import write_csv
F=B.F
R=B.R
C=B.C
ROOT=B.ROOT

def rank(r):
    return (not r['no_clip_pass'],round(r['J'],7),r['cap_Nm'])
def eligible(row,reference):
    return (row['mode']==reference['mode'] and row['condition']==reference['condition'] and
        row['cap_Nm']!=reference['cap_Nm'] and row['lead_ms']==reference['lead_ms'] and
        row['strict'] and row['clipped_after_pct']==0. and
        row['raw_peak_after_Nm']<min(row['cap_Nm'],reference['cap_Nm'])-1.e-7)
def trial(plant,labels,cache,start,src,dst):
    assert eligible(src,dst)
    plant.pair_friction[:]=start
    friction=B.coeff(plant,src['condition'])
    path=ROOT/(src['trial']+'.json')
    meta=F.read(path)
    assert meta['surface']==friction and meta['surface']==F.read(ROOT/(dst['trial']+'.json'))['surface']
    assert meta['cap_Nm']==src['cap_Nm'] and meta['shared_state_sha256']==F.SHARED
    pre,state,_=cache[meta['prefix']]
    n=pre['steps'];onset=meta['lead_ms']//2
    d=C.mj.MjData(plant);C.physical_cap(plant,25)
    C.verify_state(plant,d,state)
    with np.load(F.trace(path,src['mode'])) as tr:
        fields={k:tr[k] for k in C.FIELDS}
    assert n+len(fields['t'])==round(F.DURATION/F.DT)
    assert np.all(fields['active_cap'][:onset]==25)
    assert np.all(fields['active_cap'][onset:]==src['cap_Nm'])
    raw=(fields['ctrl'][:,C.IDX]-fields['qpos'][:,7+C.IDX])*plant.actuator_gainprm[C.IDX,0]
    assert abs(abs(raw[onset:]).max()-src['raw_peak_after_Nm'])<1.e-7
    fields['active_cap'][onset:]=dst['cap_Nm']
    audit=R.trace_step(plant,d,labels,fields,n,dst['cap_Nm'],n+onset)
    assert max(audit['errors'])<1.e-7 and not audit['raw_clipped_frames'] and not audit['physical_overrun_Nm']
    return dict(source_trial=src['trial'],source_cap_Nm=src['cap_Nm'],source_profile=src['template'],
        shoulder_Nm=src['peak_after_Nm'],source_J=src['J'],source_shoulder_sq=src['shoulder'],
        source_seconds=src['seconds'],no_software_clip=src['no_clip_pass'],
        post_software_clip_pct=src['software_clip_post_pct'],post_hardware_clips=audit['raw_clipped_frames'],
        state_hash=src['qhash'],steps=audit['steps'],max_error=max(audit['errors']))
def support(dest):
    path=ROOT/(dest['trial']+'.json')
    with np.load(F.trace(path,dest['mode'])) as ar:
        t=ar['t'];n=ar['N']
    feet=n[:,3]+n[:,4]
    assert feet.min()>=dest['min_foot_N']-1.e-7
    below=feet<10.
    return dict(min_post_gate_feet_N=float(feet.min()),at_min_feet_s=float(t[feet.argmin()]),
       under_10N_ms=float(2*below.sum()),longest_under_10N_ms=float(C.longest(below)*2),
       free_flight_ms=float(2*np.sum(feet<1.e-5)),under_5N_ms=float(2*np.sum(feet<5.)),
       support_only=dest['failures']=='support',failed_checks=dest['failures'])
def main():
    B.prepare()
    allrows=F.read(ROOT/'sensitivity.json')['rows']
    comparisons=[r for r in allrows if r['condition']!='base']
    assert len(comparisons)==60
    plant,labels,cache=B.nominal_replay()
    start=plant.pair_friction.copy()
    rows=[];tests=[]
    for dest in comparisons:
        record=dict(condition=dest['condition'],target_cap_Nm=dest['cap_Nm'],mode=dest['mode'],
            fixed_trial=dest['trial'],fixed_strict=dest['strict'],fixed_no_clip=dest['no_clip_pass'],
            found_substitute=False,substitute_trial='',substitute_no_clip=False,substitute_soft_pct=None,
            possible_strict=dest['strict'],possible_no_clip=dest['no_clip_pass'])
        record.update(support(dest))
        if not dest['strict']:
            options=[r for r in comparisons if eligible(r,dest)]
            if options:
                src=min(options,key=rank)
                res=trial(plant,labels,cache,start,src,dest)
                record.update(found_substitute=True,substitute_trial=src['trial'],
                   substitute_no_clip=src['no_clip_pass'],substitute_soft_pct=src['software_clip_post_pct'],
                   possible_strict=True,possible_no_clip=src['no_clip_pass'])
                tests.append(dict(condition=dest['condition'],target=dest['trial'],mode=dest['mode'],
                    target_cap_Nm=dest['cap_Nm'],**res))
                print(dest['trial'],dest['mode'],'via',src['trial'],res['max_error'],flush=True)
        rows.append(record)
    audit=dict(trials=tests,ledger=rows,n_substitutions=len(tests),
        max_error=max((r['max_error'] for r in tests),default=0.),
        note='Exploratory, defined after first timing outputs. Only failed fixed-policy cases are challenged. Exact simulated transition and perturbation reused. An eligible trace is not an online switching rule.')
    F.dump(ROOT/'substitution.json',audit)
    write_csv(ROOT/'substitution.csv',rows)
if __name__=='__main__':main()
