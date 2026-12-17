"""Validate raw tower records and the published JSON evidence. Keep all failures."""
from grade_archive import Archive,OUT,HERE,get,sha,packed,difference
from tower import Climb,asdict
from tower_extend import stretch
from tower_grid import variations
import argparse,json,hashlib,numpy as np
from pathlib import Path

def normalize(config):
    c=json.loads(json.dumps(config))
    c['climb_support']=asdict(Climb(**c['climb_support']))
    return c

def screen(raw,tag):
    payload=raw.read_bytes()
    assert b'Users' not in payload and b'/inspire' not in payload
    rows=sorted([json.loads(s) for s in payload.decode('utf8').splitlines() if s.strip()],key=lambda r:r['name'])
    assert len(rows)==24
    kept=[]
    for k,(v,patch) in enumerate(zip(rows,variations())):
        assert v['name']==f'q19_{k:02d}' and v['patch']==patch and 'error' not in v
        x=v['score']
        passed=(x['reason']=='complete' and abs(x['end_s']-42.5)<.002 and x['min_joint_rad']>0. and
                x['leg_min_rad']>.15 and x['min_combined_N']>=10. and x['min_foot_N']>10. and
                x['unexpected_N']<1.e-5 and x['maximum_torque_fraction']<1.-1.e-8 and
                x['rollback_mm']<20. and x['max_lateral_ball_m']<.1)
        assert bool(passed)==v['preliminary']
        if passed:kept.append(k)
    result=dict(input_sha256=hashlib.sha256(payload).hexdigest(),base='tower19a.json',end_s=42.5,
                preliminary_indices=kept,rows=rows,notes='Each screen starts from rest. No replay or release requirement at this stage. Only full validated records count as successful climbs.')
    p=OUT/(tag+'.json')
    if p.exists():raise FileExistsError(p)
    p.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(tag,kept)

def verify(tag):
    A=Archive('grade19_evidence')
    A.src.extend(['TOWER19.md','tower_archive.py','tower.py','tower_contact.py','tower_grid.py',
        'tower_suite.py','tower_extend.py','effective_grade.py'])
    filenames=['tower19a','tower19b','tower19x']
    cfg={};motion={};contact={}
    for n in filenames:
        cfg[n]=A.record(n,['continuous_loading'] if n.endswith('a') else [])
        assert asdict(Climb(**cfg[n]['climb_support']))==asdict(Climb(**get(n)['climb_support']))
        q=A.rows[n]['hashes']['qpos']
        v=A.report(n+'_straight')['rows'][0]
        assert v['name']==n and v['qhash']==q
        assert v['passed_validation']==A.rows[n]['full_passed']
        assert v['multiple_transfers']==n.endswith('x')
        e=A.report('terrain19'+n[-1])['rows'][0]
        assert e['qhash']==q and e['name']==n and e['max_state_error']<1.e-7 and e['max_load_error_N']<1.e-5
        assert e['strict']==v['simultaneous_and_chest'] and e['strict_without_chest']==v['simultaneous']
        if n!='tower19a':
            assert A.report(n+'_hz')['qhash']==q
        motion[n]=e;contact[n]=v
    a,b,x=filenames
    assert difference(normalize(cfg[a]),normalize(cfg[b]))=={'relay.pad_depth':[.000055,.000090]}
    assert stretch(HERE/(b+'.json'),16)==cfg[x]
    assert (OUT/(a+'_scene.xml')).read_bytes()==(OUT/(b+'_scene.xml')).read_bytes()
    assert all(motion[a][k]==motion[b][k] for k in motion[a] if k not in ('name','qhash'))
    assert motion[b]['breaks']['frames']==380 and motion[b]['interruption_count']==52
    events=A.report('tower_gaps')['rows']
    assert [e['name'] for e in events]==[a,b] and [len(e['events']) for e in events]==[1,0]
    assert all(r['qhash']==A.rows[r['name']]['hashes']['qpos'] for r in events)
    event=events[0]['events'][0]
    assert event['body']=='upper' and event['frame']['min_upper_gap_um']>0. and not event['frame']['geometric_contact_count']
    comparison=A.report('tower_timing')
    assert [r['name'] for r in comparison['rows']]==filenames
    for r in comparison['rows']:
        v=contact[r['name']]
        assert v['qhash']==r['qhash']
        for k in ('simultaneous','simultaneous_and_chest'):
            # grade_windows extends the interval dictionary with load and
            # slip fields. Check every field of the independent time bounds.
            assert all(r[k][key]==value for key,value in v[k].items())
    prefix=comparison['contrasts'][0]
    assert prefix['first']==a and prefix['second']==b and prefix['prefix']['ctrl']['shared']==18012
    u,w=[np.load(OUT/(n+'.npz')) for n in (a,b)]
    for k,row in prefix['prefix'].items():
        limit=row['shared'];assert packed(u[k][:limit])==row['prefix_hash']==packed(w[k][:limit])
    v=contact[x]['witness']
    assert v['frames']==4189 and v['alternation']['transfers']==21
    assert v['chest_N_min_mean_max'][0]>10. and v['foot_pair_N_min_mean_max'][0]>10. and v['ball_ground_min_N']>10.
    assert all(z>0. for z in v['alternation']['same_foot_stride_mm'])
    report=A.report('tower_forces')['rows'][0]
    assert report['qhash']==A.rows[x]['hashes']['qpos'] and report['n']==2660
    assert v['period_s'][0]<=report['interval_s'][0]<report['interval_s'][1]<=v['period_s'][1]
    assert abs(report['mean_ball_rolling_error_N'])<1.e-6
    assert A.report('repeat19x_match')['hashes']==A.rows[x]['hashes']
    screening=A.report('tower_grid_screen')
    assert screening['preliminary_indices']==[2,3,4,5,12,13,14,15,21,22,23]
    A.close(tag,accepted=[b,x],strict_transfers=[x],rejected=[a],included_reference_run=x,
        note='The unbroken three-or-more-exchange test is a separate criterion beyond the 23 original checks. The tolerance windows never override that stricter test.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('--screen',type=Path)
    a=p.parse_args()
    if a.screen:screen(a.screen,a.tag)
    else:verify(a.tag)
