"""Compare identical policy sets without overcounting adaptively searched cells.

The fixed panel is retrospective, not preregistered. Success means a fully
audited trajectory and the retained hold. Counts describe named controllers,
not random trials. Check that voluntary tighter ceilings are still usable on
stronger arms, and quantify how closely the realized motions coincide.
"""
import numpy as np
import fair_push as F
from fair_summary import best,write_csv

SHARED_MENU=('standard','ramp','clip','warn','close','lean')
CAPS=(6,7,8,9,10,13)
def panels(rows):
    stop=lambda cap:tuple(sorted({r['policy'] for r in rows if r['cap_Nm']==cap and r['policy'].startswith('settle_')}))
    for cap in CAPS:
        # late_hold and carry7 are the same control law for cap <= 7.
        last='late_hold' if cap<=7 else 'carry7'
        yield 'fixed',4324,cap,SHARED_MENU+(last,)
    yield 'nominal',4324,25,('standard','budget','close','lean','carry7')
    for ms in (3800,4180,4324,4560):
        yield 'timing6',ms,6,('clip','late_hold','lean','gentle_hi')+stop(6)
    for ms in (3420,3800,4180,4324,4560):
        yield 'timing7',ms,7,('standard','late_hold','lean','gentle_hi')+stop(7)
    for cap in (6,7):
        yield 'box',4324,cap,('near12','mild15','mild18','mild21','late_hold')

def frontier(rows,h):
    names=('all_positive_J_'+h,'shoulder_norm_sq_Nm2s_'+h,'seconds_'+h)
    valid=[r for r in rows if r['passed_'+h]]
    keep=[]
    for r in valid:
        # Allow an inconsequential last-digit difference in identical motions.
        if any(all(s[k]<=r[k]+1.e-7 for k in names) and any(s[k]<r[k]-1.e-7 for k in names)
               for s in valid):continue
        keep.append(dict(mode=r['mode'],policy=r['policy'],J=r[names[0]],shoulder=r[names[1]],
                         elapsed_s=r[names[2]],hardware_clip_pct=r['clipped_after_pct'],
                         controller_clip_pct=r['software_clip_post_pct']))
    return keep

def compare(entries,h):
    out={}
    for m in F.MODES:
        rows=[x for x in entries if x['mode']==m]
        pass_list=[x['policy'] for x in rows if x['passed_'+h]]
        out[m+'_clean']=sum(x['clean_'+h] for x in rows)
        out[m+'_pass']=len(pass_list)
        out[m+'_names']=' '.join(pass_list)
        for name,col in (('work','all_positive_J'),('shoulder','shoulder_norm_sq_Nm2s'),('time','seconds')):
            pick=best(rows,h,col)
            for key in ('policy','J','shoulder','seconds','clipped_pct','both_clip_pct'):
                out[m+'_'+name+'_'+key]=pick[key] if pick else None
    for k in ('J','shoulder','seconds'):
        a,b=[out[m+'_work_'+k] for m in F.MODES]
        out['best_work_chest_minus_hands_pct_'+k]=100.*(b/a-1.) if a and b else None
    return out

def matched(rows):
    out=[]
    for x in rows:
        if x['mode']!='hands':continue
        for h in ('350','500'):
            y=next(r for r in rows if r['mode']=='hybrid' and r['trial']==x['trial'])
            ans=dict(trial=x['trial'],lead_ms=x['lead_ms'],cap_Nm=x['cap_Nm'],policy=x['policy'],height_mm=int(h))
            for r in (x,y):
                m=r['mode']
                ans[m+'_clean']=r['clean_'+h];ans[m+'_pass']=r['passed_'+h]
                for nm,k in (('work_J','all_positive_J'),('shoulder','shoulder_norm_sq_Nm2s'),
                             ('time_s','seconds'),('whole_squared','all_norm_sq_Nm2s')):
                    ans[m+'_'+nm]=r[k+'_'+h] if r['passed_'+h] else None
            for metric in ('work_J','shoulder','time_s','whole_squared'):
                a,b=[ans[m+'_'+metric] for m in F.MODES]
                ans[metric+'_chest_minus_hands_pct']=100.*(b/a-1.) if a and b else None
            out.append(ans)
    return out

def compare_arrays(tag1,tag2,c1,c2,mode,before_s=None):
    def load(tag,cap):
        file=F.path(tag,4324,cap)
        with np.load(F.trace(file,mode)) as a:
            end=None if before_s is None else int(round((before_s-F.GATE)/F.DT))
            return {k:a[k][:end] for k in ('t','qpos','qvel','tau','N','ctrl')}
    a=load(tag1,c1);b=load(tag2,c2)
    assert np.array_equal(a['t'],b['t'])
    if before_s is not None:assert len(a['t'])==round((before_s-F.GATE)/F.DT)
    diffs={k:float(np.max(abs(a[k]-b[k]))) for k in a}
    return dict(baseline=F.rid(tag1,4324,c1),test=F.rid(tag2,4324,c2),mode=mode,
                steps=len(a['t']),before_s=before_s,max_error=diffs)

def validate(rows):
    checks=[]
    for m in F.MODES:
        for old,new in [('warn','gentle_hi'),('warn_last','late_hold')]:
            end=min(42.78,next(r['duration_s'] for r in rows if r['mode']==m and r['trial']==F.rid(old,4324,7)))
            a=compare_arrays(old,new,7,7,m,end)
            assert not any(a['max_error'].values())
            checks.append(a)
        base=next(r for r in rows if r['mode']==m and r['trial']==F.rid('late_hold',4324,7))
        assert base['passed_500']
        hashes=set()
        for c in (8,9,10,13,25):
            r=next(r for r in rows if r['mode']==m and r['trial']==F.rid('carry7',4324,c))
            hashes.add(r['qhash'])
            assert not r['clip_steps'] and r['passed_500']
            assert r['software_clip_post_steps']==base['clip_steps']
            a=compare_arrays('late_hold','carry7',7,c,m)
            checks.append(a)
        assert len(hashes)==1
    return checks

def main():
    source=F.read(F.ROOT/'fair_summary.json')
    assert source['all_replayed'] and all(r['audit_ok'] for r in source['rows'])
    assert source['policies']['late_hold']=={k:v for k,v in source['policies']['carry7'].items() if k!='virtual_Nm'}
    rows=source['rows']
    panels_out=[];fronts=[]
    for group,lead,cap,menu in panels(rows):
        entries=[r for r in rows if r['cap_Nm']==cap and r['lead_ms']==lead and r['policy'] in menu]
        for mode in F.MODES:assert sorted(r['policy'] for r in entries if r['mode']==mode)==sorted(menu)
        for h in ('350','500'):
            k=dict(panel=group,lead_ms=lead,cap_Nm=cap,n_policies=len(menu),policies=' '.join(menu),height_mm=int(h))
            panels_out.append(dict(**k,**compare(entries,h)))
            fronts.append(dict(**k,non_dominated=frontier(entries,h)))
    pairs=matched(rows)
    checks=validate(rows)
    result=dict(gate_sha=F.SHARED,fixed_panel=panels_out,non_dominated=fronts,paired=pairs,
                trajectory_checks=checks,note='Retrospective policy sets. Each row is deterministic, not a success probability.')
    F.dump(F.ROOT/'panel.json',result)
    write_csv(F.ROOT/'panel.csv',panels_out);write_csv(F.ROOT/'paired.csv',pairs)
    for r in panels_out:
        if r['height_mm']==500:
            print(r['panel'],r['lead_ms'],r['cap_Nm'],r['hands_names'],'|',r['hybrid_names'],flush=True)
    return result

if __name__=='__main__':main()
