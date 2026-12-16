"""Score a local timing forecast frozen before the specified branch runs."""
from pathlib import Path
import hashlib,json
import fair_push as F
from fair_summary import write_csv

BASE=Path(__file__).resolve().parent
CHECK='1788daba4ec703a5b3ae30c5ceb3ec32ae62b4181b26bc92f8835adbd35d4b98'
def recipe():
    for d in ('recipes','study_recipes','outputs/fair'):
        p=BASE/d/'timing_forecast.json'
        if p.is_file():
            raw=p.read_text(encoding='utf-8-sig').strip()
            assert hashlib.sha256(raw.encode('utf8')).hexdigest()==CHECK
            return json.loads(raw)
    raise FileNotFoundError('timing_forecast.json')
def main():
    test=recipe()
    meta=F.read(F.ROOT/'fair_summary.json')
    assert test['state']==F.SHARED==meta['branch_state'] and meta['all_replayed']
    table={(r['cap_Nm'],r['lead_ms'],r['mode'],r['policy']):r for r in meta['rows']}
    tests=[]
    for cap,lead in test['conditions']:
        assert lead!=test['calibration_lead_ms']
        plan='hybrid' if lead>=test['switch_threshold_ms'] else 'hands'
        row=dict(cap_Nm=cap,lead_ms=lead,scheduled_role=plan,calibration=False)
        fixed={}
        for m in F.MODES:
            p=test['modes'][m]
            r=table[cap,lead,m,p];fixed[m]=r
            assert r['audit_ok']
            options=[table[cap,lead,m,x] for x in test['modes'].values()]
            ok=[z for z in options if z['passed_500']]
            best=min(ok,key=lambda z:z['all_positive_J_500']) if ok else None
            for k in ('policy','clean_350','clean_500','passed_500','clip_steps','any_post_pct',
                      'held_height_mm','peak_after_Nm','status','failures'):
                row[m+'_'+k]=r[k]
            for k in ('all_positive_J_500','shoulder_norm_sq_Nm2s_500','seconds_500'):
                row[m+'_'+k]=r[k] if r['passed_500'] else None
            row[m+'_same_pair_menu_pass']=bool(ok)
            row[m+'_best_from_pair']=best['policy'] if best else None
        row['scheduled_pass']=fixed[plan]['passed_500']
        row['predicted_no_clip_hybrid_pass']=bool(fixed['hybrid']['passed_500'] and
            not fixed['hybrid']['clip_steps']) if plan=='hybrid' else None
        for k in ('all_positive_J_500','shoulder_norm_sq_Nm2s_500','seconds_500'):
            a,b=[row[m+'_'+k] for m in F.MODES]
            row['paired_diff_pct_'+k]=100.*(b/a-1.) if a and b else None
        tests.append(row)
    chosen=[r for r in tests if r['scheduled_role']=='hybrid']
    ratio=lambda key:sum(r[key] for r in tests)
    summary=dict(recipe_hash=CHECK,conditions=len(tests),primary_count=len(chosen),
        primary_success=sum(r['predicted_no_clip_hybrid_pass'] for r in chosen),
        primary_all=all(r['predicted_no_clip_hybrid_pass'] for r in chosen),
        always_hands=ratio('hands_passed_500'),always_hybrid=ratio('hybrid_passed_500'),
        prescribed_rule=ratio('scheduled_pass'),best_menu_hands=ratio('hands_same_pair_menu_pass'),
        best_menu_hybrid=ratio('hybrid_same_pair_menu_pass'),
        oracle_either=sum(r['hands_passed_500'] or r['hybrid_passed_500'] for r in tests))
    print('Local timing check',summary,flush=True)
    F.dump(F.ROOT/'timing_test.json',dict(summary=summary,rows=tests,forecast=test))
    write_csv(F.ROOT/'timing_test.csv',tests)
    return summary
if __name__=='__main__':main()
