"""Equal gravitational work on the sphere after identical-state decisions.

Compare every arm/chest pair that passes the same strict criteria. Failed
and incomplete cases remain visible in the ledger but never receive an
energy ranking. Integrate every actuator's positive work separately using
the ACTUAL, hard-clipped moments and midpoint joint angular velocities.
"""
from pathlib import Path
import numpy as np
import xml.etree.ElementTree as ET
import csv,json,argparse

HERE=Path(__file__).resolve().parent
OUT=HERE/'outputs'
PLANT=OUT/'transfer'/'ramp_chest_15b.xml'
CROOT=OUT/'caps'
BROOT=OUT/'caps_unaware'
HEIGHTS=(100,200,300,350,400)
SHOULDER=[15,16,17,22,23,24]
GROUPS=dict(shoulder=SHOULDER,arms=list(range(15,29)),legs=list(range(12)),waist=[12,13,14],all=list(range(29)))
MODES=('hands','hybrid')
def read(p):return json.loads(p.read_text(encoding='utf8'))
def trial(prefix,kind):
    with np.load(prefix.with_name(prefix.stem+'_'+kind+'.npz')) as a:
        return {k:a[k] for k in ('t','qpos','qvel','tau','active_cap','N')}
def window(a,h,g,t0):
    t=a['t'];v=a['qvel']
    rise=-(a['qpos'][:,36:39]-a['qpos'][0,36:39])@g/np.linalg.norm(g)
    i=np.flatnonzero(rise>=h)
    if not len(i):return None
    j=i[0]
    zone=np.arange(j)
    assert abs(t[0]-t0)<1.e-8 and j>0
    ratio=(h-rise[j-1])/(rise[j]-rise[j-1])
    dt=np.diff(t[:j+1]);dt[-1]*=ratio
    z=a['tau'][zone]
    w0=v[zone,6:35];w1=v[zone+1,6:35]
    power=z*(w0+w1)*.5
    result={}
    for group,u in GROUPS.items():
        energy=dt[:,None]*power[:,u]
        sum_pos=float(np.maximum(energy,0.).sum())
        result[group]=dict(positive_J=sum_pos,
            left_positive_J=float((dt[:,None]*np.maximum(z[:,u]*w0[:,u],0.)).sum()),
            right_positive_J=float((dt[:,None]*np.maximum(z[:,u]*w1[:,u],0.)).sum()),
            net_J=float(energy.sum()),
            norm_sq_Nm2s=float(dt@np.sum(z[:,u]**2,axis=1)),
            peak_Nm=float(abs(z[:,u]).max()))
    chest=a['N'][zone,2];total=a['N'][zone,:3].sum(axis=1)
    duration=float(dt.sum())
    return dict(seconds=duration,end_s=t0+duration,stone_J=float(h*np.linalg.norm(g)*30.),
        seconds_derated=float(dt@(a['active_cap'][zone]<24.99)),chest_pct=float(100.*(dt@chest)/(dt@total)),groups=result)

def calculate(partial=False):
    g=np.fromstring(ET.parse(PLANT).getroot().find('option').get('gravity'),sep=' ')
    result=read(CROOT/('comparison_partial.json' if partial else 'comparison.json'))
    if not partial:assert result['audits_ok']
    refs=OUT/'rise'/'equal_height.json'
    if refs.is_file():base=read(refs)['cases']['plateau']['heights']
    else:base={}
    table=[];pairs=[]
    for row in result['pairs']:
        info=row['information'];sch=row['schedule'];cap=row['cap_Nm']
        entry={**row,'equal_height':{}}
        pairs.append(entry)
        if not all(row[k]=='pass' for k in MODES):continue
        root=CROOT if info=='aware' else BROOT
        src=root/(sch+'_c%02d.json'%cap)
        a,b=[trial(src,k) for k in MODES]
        assert all(np.array_equal(a[x][0],b[x][0]) for x in ('qpos','qvel'))
        for mm in HEIGHTS:
            u,v=[window(z,mm/1000.,g,row['gate_s']) for z in (a,b)]
            if not u or not v:continue
            if cap==25 and str(mm) in base:
                for key,z in zip(MODES,(u,v)):
                    assert abs(base[str(mm)][key]['positive_J']-z['groups']['all']['positive_J'])<1.e-6
            dif=lambda key,value:100.*(v['groups'][key][value]/u['groups'][key][value]-1.)
            delta=dict(positive_pct=dif('all','positive_J'),left_positive_pct=dif('all','left_positive_J'),
                right_positive_pct=dif('all','right_positive_J'),
                shoulder_sq_pct=dif('shoulder','norm_sq_Nm2s'),time_pct=100.*(v['seconds']/u['seconds']-1.))
            entry['equal_height'][mm]=dict(hands=u,hybrid=v,delta=delta)
            raw=dict(information=info,schedule=sch,cap_Nm=cap,mm=mm,**delta)
            for kind,z in zip(MODES,(u,v)):
                raw.update({kind+'_'+k:val for k,val in z.items() if k!='groups'})
                for group,p in z['groups'].items():
                    raw.update({kind+'_'+group+'_'+k:val for k,val in p.items()})
            table.append(raw)
            if mm==350:
                print('%7s %8s %2d  %.2f -> %.2f J  %+.2f%%, squared shoulder %+.2f%%, time %+.2f%%'%(
                    info,sch,cap,u['groups']['all']['positive_J'],v['groups']['all']['positive_J'],
                    delta['positive_pct'],delta['shoulder_sq_pct'],delta['time_pct']),flush=True)
    obj=dict(heights_mm=HEIGHTS,gravity_mps2=g.tolist(),strict_pairs=sum(bool(x['equal_height']) for x in pairs),
        pairs=pairs,all_pairs_audited=result['audits_ok'],
        note='Begin at the same decision time. Compare first passage at matched positive stone height. '
         'A different duration or final robot state is allowed. No motor heat or electrical model.')
    tag='energy_partial' if partial else 'energy'
    (CROOT/(tag+'.json')).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')
    with (CROOT/(tag+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=table[0].keys());w.writeheader();w.writerows(table)
def voluntary():
    # With active planning bounds, raw shoulder demand was always inside the
    # hard cap. Repeat the same command sequences on the untouched nominal
    # 25 Nm plant to test whether these are also feasible voluntary ceilings.
    import cap_replay as R
    m=R.mj.MjModel.from_xml_path(str(PLANT))
    R.physical_cap(m,25)
    g=m.opt.gravity.copy()
    spec=read(PLANT.with_suffix('.json'))
    labels=R.terrain.contact_labels(m,R.terrain.Surface(R.terrain.Grade(**spec['grade'])))
    prefix,gate,_,state,_=R.load_prefix(CROOT/'common25.npz')
    proof=read(CROOT/'comparison.json')
    assert proof['audits_ok'] and proof['solver_state_sha']==R.digest(state)
    rows=[];records=[]
    for cap in R.CAPS:
        path=CROOT/('at_gate_c%02d.json'%cap)
        desc=read(path)
        for k in MODES:
            record=desc['branches'][k]
            with np.load(path.with_name(path.stem+'_'+k+'.npz')) as z:
                a={name:z[name] for name in R.FIELDS}
            a['active_cap'][:]=25.
            d=R.mj.MjData(m)
            R.verify_state(m,d,state)
            check=R.trace_step(m,d,labels,a,len(prefix['t']),25,0)
            assert max(check['errors'])<1.e-7 and check['physical_overrun_Nm']==0.
            raw=dict(mode=k,planner_reference_Nm=cap,actual_planner_upper_Nm=.94*cap,
                physical_plant_upper_Nm=25.,status='pass' if record['strict'] else 'quality' if record['task'] else 'fail',
                replay_abs_max=max(check['errors']),physical_clipped_steps=check['raw_clipped_frames'],
                rollback_mm=record['max_rollback_m']*1000.,min_foot_N=record['min_foot_N'],
                min_upper_N=record['min_contact_N'],peak_shoulder_Nm=record['post_gate_peak_Nm'])
            assert raw['physical_clipped_steps']==0
            data={**raw,'equal_height':{}}
            if record['strict']:
                for mm in HEIGHTS:
                    y=window(a,mm/1000.,g,gate['trigger_s'])
                    if not y:continue
                    data['equal_height'][mm]=y
                    if mm==350:
                        for name,group in y['groups'].items():
                            raw[name+'_positive_J']=group['positive_J']
                            raw[name+'_norm_sq_Nm2s']=group['norm_sq_Nm2s']
                        raw['seconds']=y['seconds']
                        print('Stock plant, planner %.2f Nm'%(.94*cap),k,'%.2f J'%raw['all_positive_J'],flush=True)
            records.append(data);rows.append(raw)
    obj=dict(gate=gate,physical_shoulder_Nm=25.,modes=MODES,planner_reference_Nm=R.CAPS,
        criterion='Original strict criteria. Reference x 0.94 is the QP upper bound.',
        scope='Nominal-plant feasibility replay from the same detected state. '
        'The stored position-controller commands were integrated with no physical derating. '
        'The exact replay tests the feasibility of a voluntary planning limit, not a new policy optimization.',
        records=records)
    (CROOT/'voluntary.json').write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')
    with (CROOT/'voluntary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        tab=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        tab.writeheader();tab.writerows(rows)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--partial',action='store_true')
    opt=ap.parse_args()
    calculate(opt.partial)
    if not opt.partial:voluntary()
