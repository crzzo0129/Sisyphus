"""Audit long-climb palm controls and their same-cycle counterpart."""
from grade_archive import Archive,OUT,HERE,get,sha,packed,difference
from pathlib import Path
import argparse,hashlib,json,numpy as np

def recipe(name):
    return json.loads((HERE/(name+'.json')).read_text(encoding='utf8'))

def record(A,name,expect):
    plain=name=='plain19x'
    settings=recipe('tower19x' if plain else name)
    if not plain:A.src.append(name+'.json')
    meta=get(name);base=recipe('tower19x')
    assert all(settings[k]==v for k,v in base.items())
    assert all(meta.get(k)==settings.get(k) for k in ('relay','support','offsets','stop_delay_cycles',
                 'preload','lateral','sustain','climb_support'))
    assert meta['late_balance']==settings['recovery']
    assert meta['pilot']['capture']==plain and meta['palms_only']
    assert meta['scene']['mass']==meta['nominal_mass']==settings['mass']==30.
    assert (OUT/(name+'_scene.xml')).read_bytes()==(OUT/'tower19x_scene.xml').read_bytes()
    raw=OUT/(name+'.npz');x=np.load(raw)
    hashes={k:packed(x[k]) for k in sorted(set(x.files)-{'meta'})}
    assert len(hashes)==35 and x['chest_N'].max()<1.e-6
    q=hashes['qpos'];audit=A.report(name+'_audit')
    assert q==meta['qhash']==audit['qpos_sha256'] and audit['checks']['actual_replay'] and audit['checks']['no_external_support']
    A.rows[name]=dict(hashes=hashes,raw_sha256=sha(raw),frames=len(x['t']),replay_passed=audit['passed'],
                      full_passed=False,failed_full_checks=None)
    if plain or name=='palm19A':
        assert meta['reason']=='unstable' and not audit['passed'] and not audit['checks']['joint_margin']
        if plain:assert meta['events']['chest_pad/shell_left_wrist_pitch_link']>10.
        else:assert meta['score']['end_s']>44.10
        return
    proof=A.report(name+'_validated')
    assert len(proof['checks'])==23 and proof['mass_kg']==30. and abs(proof['grades'][1]-19.)<1.e-7
    assert proof['controller_hz']==500. and proof['frames']==len(x['t'])==51130
    assert proof['checks']['palms_only_no_chest_contact']
    assert all(hashes[k]==v for k,v in proof['hashes'].items())
    for suffix,field in [('_raw','qpos_sha256'),('_outcome','qhash'),('_impact','qhash'),('_rolling','qhash')]:
        assert A.report(name+suffix)[field]==q
    axis=A.report(name+'_normals')
    assert axis['qhash']==q and axis['count_loaded']==0
    failed=[k for k,v in proof['checks'].items() if not v]
    assert failed==expect and proof['passed']==(not expect)
    A.rows[name].update(full_passed=proof['passed'],failed_full_checks=failed)
    if proof['passed']:
        train=OUT/(name+'_reference_50hz.npz');z=np.load(train)
        assert A.report(name+'_reference_50hz')['qhash']==q
        assert proof['training_samples']*10==proof['frames']
        for f in ('qpos','qvel'):assert np.array_equal(z[f],x[f][::10])
        for k,key in [('ctrl','ctrl_substeps'),('pad_delta','action_correction_substeps')]:
            assert np.array_equal(z[key].reshape(-1,29),x[k])
        A.rows[name]['reference_50hz_sha256']=sha(train)
    print(name,len(hashes),len(x['t']),failed,flush=True)

def verify(tag,main):
    A=Archive('tower_evidence')
    A.src.extend(['PALM19.md','palm_tower.py','tower_pair.py','palm_contact.py','palm_archive.py',
                  'tower_work.py','tower_damping.py','palm_prefix.py','palm_cycles.py','palm_rebuild.py'])
    base='tower19x'
    A.rows[base]=get('tower_evidence')['rows'][base]
    assert A.rows[base]['hashes']['qpos']==packed(np.load(OUT/'tower19x.npz')['qpos'])
    for n,f in [('plain19x',None),('palm19M',['sole_support']),('palm19Q',[]),('palm19A',None),(main,[])]:record(A,n,f)
    assert difference(recipe('palm19M'),recipe('palm19Q'))=={'lateral.boost':[-1.3,-1.]}
    p=recipe(main);p.pop('sustain')
    assert p==recipe('palm19M')
    transition=A.report('palm19_transition')
    assert transition['qhash']==[A.rows[n]['hashes']['qpos'] for n in ('palm19A',main)]
    assert transition['prefix']['ctrl']['first_change_s']>44.1 and len(transition['prefix'])==13
    for name in ('palm19A',main):
        x=np.load(OUT/(name+'.npz'))
        for key,row in transition['prefix'].items():
            assert packed(x[key][:row['shared_samples']])==row['prefix_hash']
            assert packed(x[key][19390:22050])==row['fixed_hash']
    gap=A.report('palm19M_gaps')['rows'][0]
    assert gap['qhash']==A.rows['palm19M']['hashes']['qpos'] and gap['lost_foot_frames']==1
    event=gap['events'][0]
    assert event['body']=='foot' and not event['frame']['geometric_contact_count'] and event['frame']['cylinder_gap_um']>0.
    prefix=A.report('palm19_prefix')
    assert prefix['shared_steps']==7360 and len(prefix['same_prefix_hashes'])==13
    assert set(prefix['cases'])==set(A.rows)
    for name,case in prefix['cases'].items():
        assert case['qhash']==A.rows[name]['hashes']['qpos']
        x=np.load(OUT/(name+'.npz'))
        for key,digest in prefix['same_prefix_hashes'].items():assert packed(x[key][:7360])==digest
    for pair,cost,damp,control in [('trial19q','cost19q','damping19q','palm19Q'),('match19x','cost19x','damping19x',main)]:
        data=A.report(pair);energy=A.report(cost);friction=A.report(damp)
        assert energy['pair']==pair and friction['mechanical']==cost
        assert data['cycles']==7 and data['matched_initial_steps']==7360 and all(data['same_history'].values())
        assert data['support_cap_schedule_steps']==25630 and data['same_xml_hash']==sha(OUT/(base+'_scene.xml'))
        for side,n in [('relay',base),('control',control)]:
            case=data[side];force=data['loads'][side];r=energy['rows'][side];z=friction['rows'][side]
            assert case['trace']==n and case['qhash']==A.rows[n]['hashes']['qpos']==force['qhash']==r['qhash']==z['qhash']
            assert [case['start_s'],case['stop_exclusive_s']]==[38.78,44.1]==r['interval_s']
            assert case['frames']==force['n']==r['frames']==2660
            assert abs(force['mean_ball_rolling_error_N'])<1.e-6
            assert abs(r['midpoint']['unaccounted_J'])<1. and r['max_constraint_work_error_J']<1.e-7
            assert abs(r['midpoint']['passive_J']+z['groups']['all']['damping_work_lost_J'])<1.e-6
    q=A.report('direct19q')
    assert not q['passed'] and q['rows'][0]['fixed']['same_face_and_loaded_samples']==2528
    assert q['rows'][0]['qhash']==A.rows['palm19Q']['hashes']['qpos']
    strict=A.report('strict19x');assert strict['passed']
    posture=A.report('posture19x')
    for item,side,n in zip(strict['rows'],('relay','control'),(base,main)):
        assert item['qhash']==A.rows[n]['hashes']['qpos']==posture['runs'][side]['qhash']
        assert item['fixed']['all_same_face_loaded'] and item['fixed']['same_face_and_loaded_samples']==2660
        assert item['fixed']['alternation']['transfers']>=3 and item['fixed']['palm_swaps']>=6
    cycles=A.report('cycles19x')
    assert cycles['pair']=='match19x'
    for key,n in [('relay',base),('control',main)]:
        assert cycles['qhash'][key]==A.rows[n]['hashes']['qpos'] and len(cycles['rows'][key])==7
    assert A.report('repeat19palms_match')['hashes']==A.rows[main]['hashes']
    # T changes the late exit only. The main common-prefix report has
    # already checked the four controls plus the sternum run.
    record(A,'palm19T',[])
    variant=A.report('strict19t')
    assert variant['passed'] and variant['rows'][0]['fixed']==strict['rows'][1]['fixed']
    assert variant['rows'][0]['qhash']==A.rows['palm19T']['hashes']['qpos']
    pulse=A.report('palm19_transition_t')
    assert pulse['qhash']==[A.rows[n]['hashes']['qpos'] for n in ('palm19A','palm19T')]
    assert pulse['prefix']['ctrl']['shared_samples']==transition['prefix']['ctrl']['shared_samples']
    alt=np.load(OUT/'palm19T.npz')
    for key,row in pulse['prefix'].items():
        assert packed(alt[key][19390:22050])==row['fixed_hash']==transition['prefix'][key]['fixed_hash']
    rebuilt=set()
    for suffix in ('early','q','m','t'):
        for result in A.report('palm19_rebuild_'+suffix)['rows']:
            name=result['name']
            assert result['hashes']==A.rows[name]['hashes']
            assert result['script_sha256']==sha(HERE/'palm_tower.py')
            assert result['recipe_sha256']==sha(HERE/result['recipe'])
            rebuilt.add(name)
    assert rebuilt=={'plain19x','palm19A','palm19M','palm19Q','palm19T'}
    A.close(tag,accepted=[base,'palm19Q',main,'palm19T'],strict_seven_cycles=[base,main,'palm19T'],
            incomplete=['plain19x','palm19A'],rejected_full=['palm19M'],included_reference_run=main,
            note='The strict pair and its alternate palm exit share the additional same-face guarantee on all 2660 samples. Frequencies and power decompositions are descriptive.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('main')
    verify(**vars(p.parse_args()))
