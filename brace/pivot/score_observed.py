"""Validate and summarize the recorded 2 ms load screens. Standard library only."""
import argparse
import json
from pathlib import Path
from collections import Counter

def pairs(directory,group):
    prefix=directory/'observed_fixed'
    suffix='-mixed' if group=='noise' else group
    first=prefix.with_name('observed_fixed'+suffix+'.json')
    second=prefix.with_name('observed_'+('noise' if group=='noise' else 'adaptive'+suffix)+'.json')
    A=json.loads(first.read_text(encoding='utf8'))
    B=json.loads(second.read_text(encoding='utf8'))
    n={'':31,'-mixed':16,'-stress':32,'noise':16}[group]
    assert len(A)==len(B)==n
    assert len(set(tuple(a['offsets']) for a in A))==n
    labels=['mass_kg','slope_deg','lateral_mm']
    scores=Counter()
    for i,(a,b) in enumerate(zip(A,B)):
        assert a['offsets']==b['offsets'] and a['full'] and b['full']
        assert not a['adaptive'] and b['adaptive'] and a['estimated'] is None
        assert b['estimated'] is not None and len(b['estimated'])==3
        for row in (a,b):
            assert row['interval_s']==.002 and not row['external']
            assert row['success']==(not row['failures'])
            assert row['sphere_ground']['samples']==round(row['duration_s']/.002)
            if not row['success']:continue
            # The strict 1,582-pair nominal audit is a separate test.
            assert row['duration_s']==69.5 and row['sphere_ground']['accepted']
            assert row['pressure_min_N']>=5. and row['support_min_N']>=20.
            assert row['impulse_extra_Ns']<=1e-7 and row['qmargin_rad']>=0.
            assert row['torque_fraction']<=1.00001 and row['entry_mm']>=400.
            assert row['dual_fraction']>=.99 and row['progress_mm']>=3500.
            assert row['retreat_mm']<20. and row['end_speed_mm_s']<=5.
            assert row['heading_abs_deg']>=174. and min(row['feet_abs_deg'])>=170.
            assert row['clearance_mm_20ms']>=0.
            assert all(k['miss']==0 for k in row['surface'].values())
        scores[a['success'],b['success']]+=1
    def summarize(rows):
        valid=[row for row in rows if row['success']]
        def smallest(key):return min((row[key] for row in valid),default=None)
        return dict(passed=len(valid),completed=sum(r['duration_s']==69.5 for r in rows),
                    per_rule_failures=dict(Counter(k for row in rows for k in row['failures'])),
                    max_retreat_mm=max((r['retreat_mm'] for r in valid),default=None),
                    min_self_clearance_mm=smallest('clearance_mm_20ms'),
                    min_joint_margin_rad=smallest('qmargin_rad'),
                    min_ground_N=min((r['sphere_ground']['min_N'] for r in valid),default=None),
                    min_pressure_N=smallest('pressure_min_N'))
    return dict(n=n,fixed=summarize(A),adaptive=summarize(B),
                gains=scores[False,True],losses=scores[True,False],both_pass=scores[True,True],
                both_fail=scores[False,False],mean_absolute_error={
                label:sum(abs(r['offsets'][j]-r['estimated'][j]) for r in B)/n for j,label in enumerate(labels)})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',default='cases',help='Read bundled cases or generated outputs')
    args=p.parse_args()
    root=Path(__file__).resolve().parent/args.folder
    for group in ('','-mixed','noise','-stress'):
        try:row=pairs(root,group)
        except FileNotFoundError:
            print(group or 'grid','has no complete result files')
            continue
        print(group or 'grid',json.dumps(row,indent=2))
