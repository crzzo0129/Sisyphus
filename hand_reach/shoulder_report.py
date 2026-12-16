"""Consolidate every cap and failure, including common pre-branch failures."""
from pathlib import Path
import json,csv
HERE=Path(__file__).resolve().parent
OUTCAP=HERE/'outputs'/'caps'
CAPS=(25,22,19,16,13,10,7)
SCHEDULES=('full','at_gate','prepared')

def summarize():
    grid=[];rows=[]
    mapping={'full':'Both shoulders derated before the first integration step.',
        'at_gate':'Derate at the common load-triggered branch state, t=24.196 s.',
        'prepared':'Prepare from the common gate. Derate at t=28.520 s. Poses at derating differ.'}
    for schedule in SCHEDULES:
        for cap in CAPS:
            path=OUTCAP/(schedule+'_c%02d.json'%cap)
            if not path.is_file():continue
            packet=json.loads(path.read_text(encoding='utf8'))
            modes=packet['branches'];a=modes['hands'];b=modes['hybrid']
            assert a['branch_state_hash']==b['branch_state_hash']==packet['shared_state_sha256']
            case=dict(schedule=schedule,cap_Nm=cap,gate_s=packet['gate'].get('trigger_s'),
                state_sha256=packet['shared_state_sha256'])
            for key,r in modes.items():
                status='pass' if r['strict'] else ('quality' if r['task'] else 'fail')
                case[key]=status
                case[key+'_x_m']=r['x_m']
                case[key+'_t_s']=r['t_end']
                case[key+'_failures']=r['failed_checks']
                row=dict(schedule=schedule,cap_Nm=cap,mode=key,status=status,gate_s=case['gate_s'])
                for field in ('onset_s','reason','t_end','x_m','post_gate_x_m','max_y_m','max_rollback_m',
                    'end_vx_mps','end_vy_mps','peak_shoulder_Nm','post_gate_peak_Nm','cruise_peak_Nm',
                    'cruise_norm_rms_Nm','cruise_chest_pct','near_cap_ms','max_cap_overrun_Nm',
                    'min_contact_N','min_foot_N','min_ground_N','below10_ms','max_gap_ms','first_gap_s',
                    'peak_other_N','qmargin_rad','qp_ineq_max','branch_state_hash','state_hash'):
                    row[field]=r[field]
                row['failed_checks']=' '.join(r['failed_checks']);rows.append(row)
            grid.append(case)
    if not rows:return
    records=dict(axes='Six individual bilateral shoulder pitch, roll and yaw axes at the same absolute cap.',
        grid_Nm=CAPS,schedules=mapping,qp_reserve_pct=6.,thresholds=packet['thresholds'],
        status_definitions=dict(pass_='All checks passed.',quality='Reached and held the goal, but a support or total-contact threshold failed.',
          fail='Task or constraint failure. A run ending before the gate is a shared failure, not a posture comparison.'),
        count=len(grid),expected=21,all_complete=len(grid)==21,results=grid)
    records['status_definitions']['pass']=records['status_definitions'].pop('pass_')
    for c in grid:
        print('%8s %2d %7s %7s %s %s'%(c['schedule'],c['cap_Nm'],c['hands'],c['hybrid'],
            ','.join(c['hands_failures']),','.join(c['hybrid_failures'])))
    (OUTCAP/'summary.json').write_text(json.dumps(records,indent=2),encoding='utf8')
    with (OUTCAP/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        table=csv.DictWriter(f,fieldnames=rows[0].keys())
        table.writeheader();table.writerows(rows)
    return records
if __name__=='__main__':summarize()
