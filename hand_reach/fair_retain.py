"""Retest improved hand stopping under virtual clipping and shifted warnings.

The score chooses one strictly successful stop per physical limit from the
calibrated 4324 ms experiment. Both hand and hybrid modes then receive that
same policy. The secondary timing tests do not change the frozen forecast.
Publishing the small known_limit_menu.json already includes the full pairs.
"""
import argparse
import numpy as np
import fair_push as F
from fair_runner import make
from fair_summary import write_csv

LEAD=4324
def selected(cap):
    src=F.ROOT/'parking'/('settle_d4324_c%02d.json'%cap)
    screen=F.read(src)
    assert len(screen['rows'])==len(screen['settings'])+1
    successes=[r for r in screen['rows'][1:] if r['strict']]
    if not successes:return None
    first=min(successes,key=lambda r:r['score'])
    name='settle_'+first['policy']
    choice=F.read(F.path(name,LEAD,cap))
    assert choice['branches']['hands']['state_hash']==first['state_hash']
    params=screen['settings'][first['policy']]
    assert params==choice['parameters']
    return name,params

def run(caps,operation,skip):
    w=F.World()
    for cap in caps:
        res=selected(cap)
        if not res:continue
        name,params=res
        if operation in ('carry','all'):
            controller=make(dict(**params,virtual_Nm=float(cap)))
            w.run('retain'+str(cap),controller,LEAD,25,F.MODES,skip)
        if operation in ('timing','all'):
            leads=(3800,4180,4560) if cap==6 else (3420,3800,4180,4560)
            for ms in leads:w.run(name,make(params),ms,cap,F.MODES,skip)

def summary():
    rows=[]
    for cap in (6,7):
        file=F.path('retain'+str(cap),LEAD,25)
        if not file.is_file():continue
        p=F.read(file);assert p['parameters']['virtual_Nm']==cap
        param={k:v for k,v in p['parameters'].items() if k!='virtual_Nm'}
        matches=[x for x in F.ROOT.glob('settle_*_d4324_c%02d.json'%cap) if F.read(x)['parameters']==param]
        assert len(matches)==1
        old=matches[0];origin=F.read(old)
        assert F.read(F.ROOT/'checks'/file.name)['ok'] and F.read(F.ROOT/'checks'/old.name)['ok']
        for mode in F.MODES:
            a=origin['branches'][mode];b=p['branches'][mode]
            with np.load(F.trace(old,mode)) as ref,np.load(F.trace(file,mode)) as trial:
                n=min(len(ref['t']),len(trial['t']))
                assert np.array_equal(ref['t'][:n],trial['t'][:n])
                err={k:float(abs(ref[k][:n]-trial[k][:n]).max()) for k in ('qpos','qvel','tau','N')}
            assert b['post_event_clip_steps']==0
            row=dict(controller=old.stem,mode=mode,hardware_trial=file.stem,physical_Nm=25,
                virtual_Nm=cap,common_frames=n,same_duration=abs(a['t_end']-b['t_end'])<1.e-9,
                original_pass=a['strict'],new_pass=b['strict'],original_hard_clip_pct=a['post_event_clip_pct'],
                new_hard_clip_pct=b['post_event_clip_pct'],new_soft_clip_pct=b['anticipation']['software_after_pct'],
                original_hard_steps=a['post_event_clip_steps'],new_soft_steps=b['anticipation']['software_after_steps'])
            row.update({'max_abs_'+k:v for k,v in err.items()})
            rows.append(row)
    if rows:
        F.dump(F.ROOT/'retained.json',rows)
        write_csv(F.ROOT/'retained.csv',rows)
    return rows
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('op',choices=['all','carry','timing','summary'])
    ap.add_argument('--caps',type=int,nargs='+',choices=[6,7],default=[6,7])
    ap.add_argument('--skip-existing',action='store_true')
    a=ap.parse_args()
    if a.op=='summary':summary()
    else:run(a.caps,a.op,a.skip_existing)
