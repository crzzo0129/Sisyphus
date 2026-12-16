"""Audit-aware ledger of physical interventions and best available strategies.

No cost winner is assigned to failed trials. Report first-passage and held
height separately. A policy's commanded shoulder box can exceed the new
physical limit only in a separately identified saturation-tolerant group.
"""
import argparse,csv
from collections import defaultdict
import fair_push as F
import numpy as np

def row(file,meta,mode):
    z=meta['branches'][mode]
    audit=F.ROOT/'checks'/file.name
    checked=F.read(audit) if audit.is_file() else {}
    item=checked.get('branches',{}).get(mode)
    results=dict(trial=file.stem,mode=mode,policy=meta['policy'],cap_Nm=meta['cap_Nm'],lead_ms=meta['lead_ms'],
        status=z['status'],reason=z['reason'],failures=' '.join(z['failed_checks']),
        gate_sha=meta['shared_state_sha256'],model_sha=meta['initial_model_sha256'],
        audit_ok=bool(item and checked['ok'] and checked['branch_state']==meta['shared_state_sha256'] and
            item['raw_clipped_frames']==z['post_event_clip_steps'] and
            abs((item['steps']+checked['prefix_replay']['steps'])*F.DT-z['t_end'])<1.e-8),
        audit_error=checked.get('max_abs_error'),audit_overrun_Nm=checked.get('max_overrun_Nm'),
        controller=meta['parameters']['box'],planner_allowed_saturation=(meta['parameters']['box']=='saturate'),
        software_clip_pre_pct=z.get('anticipation',{}).get('pre_clip_pct',0.),
        software_clip_pre_steps=z.get('anticipation',{}).get('pre_clip_steps',0),
        software_clip_post_pct=z.get('anticipation',{}).get('software_after_pct',0.),
        software_clip_post_steps=z.get('anticipation',{}).get('software_after_steps',0),
        any_post_pct=(z['post_event_clip_pct'] or 0.)+z.get('anticipation',{}).get('software_after_pct',0.),
        no_hard_clip=(z['post_event_clip_steps']==0 and not z.get('anticipation',{}).get('pre_clip_steps',0)
                      and not z.get('anticipation',{}).get('software_after_steps',0)),
        peak_height_mm=z['peak_height_mm'],final_height_mm=z['final_height_mm'],
        duration_s=z['t_end'],hold_3s=z['held_3s'],held_height_mm=z['sustained_height_mm'],
        limit_margin_rad=z['qmargin_rad'],elapsed_rollback_mm=z['max_rollback_m']*1000.,
        abs_y_mm=z['max_y_m']*1000.,max_unintended_N=z['peak_other_N'],min_foot_N=z['min_foot_N'],
        min_upper_N=z['min_contact_N'],min_ground_N=z['min_ground_N'],max_upper_N=z['max_upper_N'],
        shoulder_peak_Nm=z['post_gate_peak_Nm'],peak_after_Nm=z['post_event_peak_Nm'],
        raw_peak_after_Nm=z['post_event_demand_peak_Nm'],qp_ineq_peak=z['qp_ineq_max'],
        planner_peak_after_Nm=z['post_event_plan_peak_Nm'],pre_planner_min_Nm=z['pre_event_plan_min_Nm'],
        clipped_after_pct=z['post_event_clip_pct'],
        clip_steps=z['post_event_clip_steps'],post_event_steps=z['post_event_steps'],
        whole_cruise_chest_pct=z['late_cruise_chest_pct'],paired_palm_frames_pct=z['paired_palm_frames_pct'],
        tail_chest_pct=z['tail_chest_pct'],hold_vx_mps=z['sustained_vx_mps'],hold_vy_mps=z['sustained_vy_mps'],
        hold_range_x_mm=z['sustained_range_x_mm'],hold_range_y_mm=z['sustained_range_y_mm'],
        qhash=z['state_hash'])
    for h,v in z['heights'].items():
        integral=v['energy']
        results.update({'reached_'+h:v['reached'],'clean_'+h:v['arrival_clean'],'passed_'+h:v['passed'],
            'seconds_'+h:integral['seconds'] if integral else None,'chest_pct_'+h:integral['chest_pct'] if integral else None})
        for key in ('all','arms','legs','waist','shoulder'):
            for metric in ('positive_J','norm_sq_Nm2s','peak_Nm'):
                results[key+'_'+metric+'_'+h]=integral['groups'][key][metric] if integral else None
    return results

def best(rows,h,objective):
    options=[r for r in rows if r['passed_'+h]]
    if not options:return None
    cols=['all_positive_J_'+h,'shoulder_norm_sq_Nm2s_'+h,'seconds_'+h]
    r=min(options,key=lambda r:(r[objective+'_'+h],r['trial']))
    return dict(trial=r['trial'],policy=r['policy'],clipped_pct=r['clipped_after_pct'],both_clip_pct=r['any_post_pct'],
        J=r[cols[0]],shoulder=r[cols[1]],seconds=r[cols[2]],min_foot_N=r['min_foot_N'],min_upper_N=r['min_upper_N'])

def table(rows,common=False):
    groups=defaultdict(list)
    for r in rows:groups[r['lead_ms'],r['cap_Nm']].append(r)
    answers=[]
    for (ms,cap),items in sorted(groups.items()):
        menus={m:{r['policy'] for r in items if r['mode']==m} for m in F.MODES}
        equal=menus['hands'] & menus['hybrid']
        for box in ('all','physical_planner','no_clip'):
            pool=[r for r in items if (not common or r['policy'] in equal) and
                  (box=='all' or (box=='no_clip' and r['no_hard_clip']) or
                   (box=='physical_planner' and not r['planner_allowed_saturation'] and not r['software_clip_pre_steps'] and not r['software_clip_post_steps']))]
            for h in ('350','500'):
                test=dict(lead_ms=ms,cap_Nm=cap,subset=box,height_mm=int(h),equal_menu=common)
                for m in F.MODES:
                    candidates=[r for r in pool if r['mode']==m]
                    test[m]=dict(n=len(candidates),menu=sorted(r['policy'] for r in candidates),
                        clean=sum(r['clean_'+h] for r in candidates),
                        pass_count=sum(r['passed_'+h] for r in candidates),
                        least_work=best(candidates,h,'all_positive_J'),
                        least_shoulder=best(candidates,h,'shoulder_norm_sq_Nm2s'),earliest=best(candidates,h,'seconds'))
                a,b=[test[m] for m in F.MODES]
                test['matched_winners']={}
                for name,target in (('least_work','J'),('least_shoulder','shoulder'),('earliest','seconds')):
                    if a[name] and b[name]:
                        u,v=a[name],b[name]
                        test['matched_winners'][name]={k:100.*(v[k]/u[k]-1.) for k in ('J','shoulder','seconds')}
                answers.append(test)
    return answers

def write_csv(outfile,records):
    with outfile.open('w',encoding='utf-8-sig',newline='') as f:
        if not records:return
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader();w.writerows(records)

def build(partial=False):
    rows=[];specs={};templates={}
    for file in sorted(F.ROOT.glob('*_d????_c??.json')):
        p=F.read(file)
        assert p['shared_state_sha256']==F.SHARED and p['gate']['trigger_s']==F.GATE
        assert p['stop_cycle']==F.STOP and p['duration']==F.DURATION
        tag=p['policy']
        assert p['parameters']==specs.setdefault(tag,p['parameters'])
        for mode,z in p['branches'].items():
            assert z['reference']==templates.setdefault(tag+'_'+mode,z['reference'])
            rows.append(row(file,p,mode))
    if not rows:raise FileNotFoundError('Run fair_push.py sweep first.')
    assert len(set(r['model_sha'] for r in rows))==1
    if not partial:assert all(r['audit_ok'] and r['audit_error']<1.e-7 for r in rows)
    scenarios=table(rows,False)+table(rows,True)
    results=dict(rows=rows,choices=scenarios,policies=specs,total=len(rows),all_replayed=all(r['audit_ok'] for r in rows),
        branch_state=F.SHARED,stop_cycle=F.STOP,duration=F.DURATION,hold_seconds=F.HOLD,
        thresholds=F.C.LIMITS,heights_mm=F.HEIGHTS)
    tag='fair_partial' if partial else 'fair_summary'
    F.dump(F.ROOT/(tag+'.json'),results)
    write_csv(F.ROOT/(tag+'.csv'),rows)
    for s in scenarios:
        if s['equal_menu'] or s['subset']!='all' or s['height_mm']!=500:continue
        print(s['lead_ms'],s['cap_Nm'],flush=True)
        for k in F.MODES:
            a=s[k]
            print(k,'clean',a['clean'],'passed',a['pass_count'],'/',a['n'],'best',a['least_work'],flush=True)
    return results

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--partial',action='store_true')
    opt=ap.parse_args()
    build(opt.partial)
