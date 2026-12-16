"""Separate shoulder command clipping from physical distance to saturation.

An actuator requested at exactly 6 Nm by a voluntary software ceiling has
substantial physical torque reserve if the real limit is 10 Nm. First
report measured peaks and margins. Counts use a numerical tolerance only,
then five and ten percent reserve as explicit sensitivity thresholds.
"""
import json
from pathlib import Path
from fair_summary import write_csv
ROOT=Path(__file__).resolve().parent/'outputs'/'boundary'

def read(name):return json.loads((ROOT/(name+'.json')).read_text(encoding='utf8'))
def annotate(r):
    cap=r['cap_Nm'];peak=r['peak_after_Nm']
    ok=r.get('strict',r.get('passed_500',False))
    if ok:assert peak is not None and peak<=cap+1.e-7
    physical=(cap-peak) if peak is not None else None
    head=100.*physical/cap if physical is not None else None
    pct=r['clipped_after_pct']
    hard=bool(ok and pct==0.)
    clean=bool(ok and r.get('no_clip_pass',r.get('no_hard_clip',False)))
    inside=bool(ok and physical>1.e-7)
    assert not inside or hard
    return dict(cap_Nm=cap,condition=r['condition'],mode=r['mode'],trial=r['trial'],template=r['template'],
        strict=ok,no_software_or_hardware_clip=clean,after_no_hardware_clip=hard,
        after_inside=inside,after_5pct=bool(ok and head>=5.-1.e-6),after_10pct=bool(ok and head>=10.-1.e-6),
        max_actual_Nm=peak,physical_headroom_Nm=physical,physical_headroom_pct=head,hard_pct=pct,
        soft_pct=r['software_clip_post_pct'],soft_before_pct=r['software_clip_pre_pct'],
        all_J=r.get('all_positive_J_500',r.get('J')) if ok else None,
        shoulder_sq=r.get('shoulder_norm_sq_Nm2s_500',r.get('shoulder')) if ok else None,
        first_500_s=r.get('seconds_500',r.get('seconds')) if ok else None)
def summarize(rows,label):
    out=[]
    for c in sorted({r['cap_Nm'] for r in rows}):
        for mode in ('hands','hybrid'):
            candidates=[r for r in rows if r['cap_Nm']==c and r['mode']==mode]
            rec=dict(sample=label,cap_Nm=c,mode=mode,total=len(candidates))
            for k in ('strict','no_software_or_hardware_clip','after_no_hardware_clip','after_inside','after_5pct','after_10pct'):
                vals=[r for r in candidates if r[k]]
                rec[k]=len(vals)
                rec[k+'_items']=' '.join(r['template'] if label=='nominal' else r['condition'] for r in vals)
            ok=[r for r in candidates if r['strict']]
            rec['lowest_peak_Nm']=min((r['max_actual_Nm'] for r in ok),default=None)
            rec['highest_headroom_pct']=max((r['physical_headroom_pct'] for r in ok),default=None)
            out.append(rec)
    return out
def main():
    nominal=[annotate(r) for r in read('grid')]
    tests=[annotate(r) for r in read('sensitivity')['rows'] if r['condition']!='base']
    assert len(nominal)==100 and len(tests)==60
    summary=summarize(nominal,'nominal')+summarize(tests,'perturbed')
    write_csv(ROOT/'headroom.csv',nominal+tests)
    write_csv(ROOT/'headroom_counts.csv',summary)
    for r in summary:
        print(r['sample'],r['cap_Nm'],r['mode'],r['strict'],r['no_software_or_hardware_clip'],
              r['after_no_hardware_clip'],r['after_inside'],r['after_5pct'],r['after_10pct'],r['highest_headroom_pct'])
if __name__=='__main__':main()
