"""Can the machine retain a controller whose measured demand fits its limit?

Use only fully qualified traces without physical clipping after the event
as transfer candidates. Their measured maximum request must remain strictly
below both limits. For each candidate actually selected for transfer,
replay its raw inputs with the target plant and test the dynamic state and
contact fields. The exercise is deterministic. It is not a robustness test
or a new independent controller tuning trial.
"""
import numpy as np
import fair_push as F
from fair_summary import write_csv
from fair_panel import SHARED_MENU,CAPS
from cap_replay import trace_step
C=F.C

def transfer_check(w,row,target):
    file=F.ROOT/(row['trial']+'.json')
    mode=row['mode']
    assert row['clip_steps']==0 and row['raw_peak_after_Nm']<min(target,row['cap_Nm'])-1.e-7
    with np.load(F.trace(file,mode)) as arch:
        data={k:arch[k] for k in C.FIELDS}
    first=len(w.front['t'])
    event=row['lead_ms']//2
    assert (data['active_cap'][event:]==row['cap_Nm']).all()
    data['active_cap'][event:]=target
    m=w.r.m;d=w.r.d
    C.physical_cap(m,25)
    C.verify_state(m,d,w.state)
    check=trace_step(m,d,w.r.labels,data,first,target,first+event)
    assert max(check['errors'])<1.e-7 and not check['raw_clipped_frames']
    return dict(source=file.stem,mode=mode,physical_replay_Nm=target,steps=check['steps'],
                max_error=max(check['errors']),hard_clips=check['raw_clipped_frames'],
                peak_demand_after_Nm=row['raw_peak_after_Nm'],nominal_limit_Nm=row['cap_Nm'])

def choose(rows,cap,field):
    options=[r for r in rows if r['cap_Nm']==cap or
             (r['clip_steps']==0 and r['raw_peak_after_Nm']<min(r['cap_Nm'],cap)-1.e-7)]
    if not options:return None
    return min(options,key=lambda r:(round(r[field],7),abs(cap-r['cap_Nm']),r['trial']))

def main():
    data=F.read(F.ROOT/'fair_summary.json')
    assert data['all_replayed']
    w=F.World();checks={};result=[]
    for group in ('fixed','full'):
        valid=[r for r in data['rows'] if r['lead_ms']==4324 and r['passed_500'] and
               (group=='full' or (r['cap_Nm'] in CAPS and r['policy'] in (*SHARED_MENU,'late_hold','carry7')))]
        for cap in (CAPS if group=='fixed' else (*CAPS,25)):
            for field in ('all_positive_J_500','shoulder_norm_sq_Nm2s_500'):
                row=dict(panel=group,physical_Nm=cap,objective=field)
                for mode in F.MODES:
                    options=[r for r in valid if r['mode']==mode]
                    winner=choose(options,cap,field)
                    transfer=bool(winner and winner['cap_Nm']!=cap)
                    row[mode+'_transferred']=transfer
                    if transfer:
                        key=winner['trial']+'_'+mode+'_at_'+str(cap)
                        if key not in checks:checks[key]=transfer_check(w,winner,cap)
                    for k in ('trial','cap_Nm','seconds_500','all_positive_J_500','shoulder_norm_sq_Nm2s_500','any_post_pct'):
                        row[mode+'_'+k]=winner[k] if winner else None
                for key in ('all_positive_J_500','shoulder_norm_sq_Nm2s_500','seconds_500'):
                    a,b=[row[m+'_'+key] for m in F.MODES]
                    row[key+'_hybrid_vs_hands_pct']=100.*(b/a-1.) if a and b else None
                result.append(row)
    F.dump(F.ROOT/'carryover.json',dict(ledger=result,transfers=checks,shared_state=F.SHARED,
        policy='Only physically unclipped candidates strictly inside both limits transfer. Repeat selected commands at the target plant without changing the controller target.'))
    write_csv(F.ROOT/'carryover.csv',result)
    print('Compatible-cap command replays',len(checks),'largest residual',max((k['max_error'] for k in checks.values()),default=None),flush=True)
    return result
if __name__=='__main__':main()
