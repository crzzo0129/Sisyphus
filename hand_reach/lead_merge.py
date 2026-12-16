"""Matched-state validation and a concise two-information timing ledger."""
import json,csv,argparse
from pathlib import Path
import math,hashlib
ROOT=Path(__file__).resolve().parent/'outputs'
WHERE={'aware':ROOT/'lead','unaware':ROOT/'lead_unaware'}
MODES=('hands','hybrid')
LEVELS=(7,10,13)
GRID=sorted([*range(0,4561,380),4324])
def read(path):return json.loads(path.read_text(encoding='utf8'))
def consecutive(grid,passing):
    if not grid or grid[-1] not in passing:return None
    bad=[t for t in grid if t not in passing]
    return next(t for t in grid if t>max(bad,default=-1))

def merge(partial=False):
    files={k:read(d/'lead_grid.json') for k,d in WHERE.items()}
    origin=files['aware']['origin_sha256']
    model=files['aware']['model_sha256']
    gate=files['aware']['gate']
    checked={}
    rows=[]
    scenarios=[]
    cuts={}
    same_digit=0
    for label,D in files.items():
        assert D['origin_sha256']==origin and D['model_sha256']==model and D['gate']==gate
        if not partial:assert D['all_audited'] and D['sampled']==42
        for x in D['records']:
            ms=x['lead_ms'];key=(ms,x['mode'])
            onset=x['state_phase_sha']
            witness=checked.setdefault(key,onset)
            if witness!=onset:raise ValueError(f'Onset state mismatch at {key}')
            if ms==0:
                assert checked[(0,'hands')]==onset
                same_digit+=1
            if not partial:assert x['audit']
            if label=='aware' and x['audit']:assert x['hard_clip_frames']==0
            rows.append(dict(knowledge=label,**x))
        for x in D['outcomes']:
            scenarios.append(dict(knowledge=label,**x))
        for cap in LEVELS:
            items=[r for r in D['outcomes'] if r['cap_Nm']==cap]
            items.sort(key=lambda x:x['lead_ms'])
            tested=[x['lead_ms'] for x in items]
            if not partial:assert tested==GRID
            info=dict(tested_ms=tested,hands_alone_strict=[],chest_alone_strict=[],both_strict=[],neither_strict=[])
            for x in items:
                h=x['hands']=='pass';c=x['hybrid']=='pass'
                choice=('both_strict' if c else 'hands_alone_strict') if h else ('chest_alone_strict' if c else 'neither_strict')
                info[choice].append(x['lead_ms'])
            for k in MODES:
                passed=[x['lead_ms'] for x in items if x[k]=='pass']
                held=[x['lead_ms'] for x in items if x[k] in ('pass','quality')]
                info[k]=dict(strict_ms=passed,
                    first_strict_ms=min(passed,default=None),
                    first_strict_with_all_later_samples_strict_ms=consecutive(tested,passed),task_ms=held)
            cuts[label+'_'+str(cap)]=info
            print(label,cap,'H',info['hands']['strict_ms'],'C',info['hybrid']['strict_ms'],flush=True)
    if not partial:
        assert same_digit==12 and len(checked)==28 and len(rows)==168
        x=read(ROOT/'caps'/'comparison.json')
        assert x['audits_ok'] and x['solver_state_sha']==origin and x['model_sha']==model
        for y in scenarios:
            ms=y['lead_ms']
            if ms not in (0,4324):continue
            matches=[r for r in x['pairs'] if r['cap_Nm']==y['cap_Nm'] and r['information']==y['knowledge']
                and r['schedule']==('at_gate' if ms==0 else 'prepared')]
            assert len(matches)==1 and all(matches[0][m]==y[m] for m in MODES)
    obj=dict(checkpoint_sha256=origin,model_sha256=model,gate=gate,lead_ms=GRID,cap_Nm=LEVELS,
        description='Time from the same load-triggered decision to imposed derating. '
            'The planner knows the new limit at activation only in the aware condition. '
            'At nonzero delays, states at activation differ between postures, while each posture '
            'has the same position and velocity at activation across caps and information conditions.',
        convention='Every first-passing value is only a sampled observation. '
            'Success need not vary monotonically with warning time.',
        complete=len(scenarios)==84 and len(rows)==168,
        all_audited=len(scenarios)==84 and all(x['audit_pass'] for x in scenarios),
        shared_state_checks=same_digit,identical_within_mode_at_each_delay=True,
        adjacent_intervals_ms=380,extra_screen_ms=4324,by_condition=cuts,scenarios=scenarios,records=rows)
    tag='combined_partial' if partial else 'combined'
    (ROOT/'lead'/(tag+'.json')).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')
    with (ROOT/'lead'/(tag+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        table=csv.DictWriter(f,fieldnames=rows[0].keys())
        table.writeheader();table.writerows(rows)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--partial',action='store_true')
    merge(ap.parse_args().partial)
