"""Verify the reported runs and limit the public document list to small artifacts."""
from relay_full import OUT,get
from pathlib import Path
import argparse,numpy as np,json,hashlib

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def measure(name):
    x=np.load(OUT/(name+'.npz'))
    meta=get(name)
    h={k:hashlib.sha256(x[k].tobytes()).hexdigest() for k in sorted(set(x.files)-{'meta'})}
    assert h['qpos']==meta['qhash']
    return dict(digests=h,frames=len(x['t']),container_sha256=sha(OUT/(name+'.npz')))

def verify(tag,main,repeat,reference,config):
    dest=OUT/(tag+'.json')
    if dest.exists():raise FileExistsError(dest)
    root=Path(__file__).resolve().parent
    old=get('relay_evidence')
    for key,value in old['files'].items():assert sha(root.parents[1]/key)==value,key
    sources=[root/q for q in ['FOOT_SUPPORT.md','foot_support.py','foot_ablation.py','foot_matrix.py',
            'foot_review.py','foot_plots.py','foot_manifest.py','heel_seam.py','foot_pair.py',
            'foot_guard.py','support17a.json','support17b.json',config]]
    files={q.relative_to(root.parents[1]).as_posix():sha(q) for q in sources}
    reports={}
    def record(name,suffix=''):
        p=OUT/(name+suffix+'.json')
        assert b'Users' not in p.read_bytes() and b'/inspire' not in p.read_bytes(),p
        reports[p.name]=sha(p)
        return get(name,suffix)
    palm='softPalm';other='redoPalm'
    cases=[main,repeat,palm,other,'softA','softB','softA_force','softA_moment','softA_ankle']
    rows={name:measure(name) for name in cases}
    for lead,copy in ((main,repeat),(palm,other)):
        assert rows[lead]['digests']==rows[copy]['digests']==record(copy,'_match')['hashes']
        assert len(rows[lead]['digests'])==35
    for case,configfile in [(main,config),(palm,config),('softA','support17a.json'),('softB','support17b.json')]:
        settings=json.loads((root/configfile).read_text(encoding='utf8'));actual=get(case)
        assert dict({'post_guard_depth_m':0.},**actual['support'])==settings['support'] and actual['relay']==settings['relay']
        assert bool(actual.get('palms_only'))==(case==palm)
    for name in (main,palm,'softA','softB'):
        h=rows[name]['digests'];validation=record(name,'_validated')
        assert len(validation['checks'])==23
        errors=[k for k,v in validation['checks'].items() if not v]
        assert errors==(['continuous_loading'] if name in ('softA','softB') else [])
        for k,d in validation['hashes'].items():assert h[k]==d
        rows[name].update(failures=errors,passed=validation['passed'])
        if name in (main,palm):
            for suffix,key in [('_audit','qpos_sha256'),('_raw','qpos_sha256'),('_outcome','qhash'),
                    ('_rolling','qhash'),('_reference_50hz','qhash'),('_impact','qhash'),('_hz','qhash')]:
                assert record(name,suffix)[key]==h['qpos']
            z=np.load(OUT/(name+'_reference_50hz.npz'))
            assert hashlib.sha256(z['ctrl_substeps'].tobytes()).hexdigest()==h['ctrl']
            assert rows[name]['frames']==len(z['t'])*10==41250
            assert all(get(name,'_hz')['model_ablation']['equal_to_headed'].values())
            scene=sha(OUT/(name+'_scene.xml'))
            assert scene==sha(OUT/'stage17b_scene.xml')
            rows[name]['training_sha256']=sha(OUT/(name+'_reference_50hz.npz'))
        else:
            for suffix,key in [('_audit','qpos_sha256'),('_raw','qpos_sha256'),('_outcome','qhash'),('_rolling','qhash')]:
                assert record(name,suffix)[key]==h['qpos']
    pair=record('matching_pressure')
    assert pair['relay']['qhash']==rows[main]['digests']['qpos']
    assert pair['control']['qhash']==rows[palm]['digests']['qpos']
    assert all(pair['same_history'].values()) and pair['cycles']==7
    assert pair['matched_nominal_foot_samples']==15250
    assert pair['control']['corrected_steps_window']==pair['relay']['corrected_steps_window']==0
    guard=record('guard_step')
    for name,c in guard['cases'].items():assert c['qhash']==rows[name]['digests']['qpos']
    event=guard['post_correction']
    assert event['first_next_load_without_N']==0. and event['first_next_load_with_N']>10.
    eq=record('impact_equivalent')
    assert eq['before']['qhash']==record('stage17c','_impact')['qhash']==get('stage17c')['qhash']
    assert eq['after']['qhash']==rows[main]['digests']['qpos']
    assert set(eq['changed_relay_settings'])=={'ankle_min','ankle_wn'}
    assert record('seam17b')['qhash']==get('stage17b')['qhash']
    check=record(reference)
    assert check['before']['qhash']==get('stage17b')['qhash']
    assert check['after']['qhash']==rows[main]['digests']['qpos']
    assert check['relative_change_percent']['peak_N']<0.
    im=OUT/(reference+'.png')
    reports[im.name]=sha(im)
    ablation=record(reference,'_ablation')
    for row in ablation['rows'].values():
        assert get(row['tag'])['qhash']==row['qhash']
    survey=dict(files=files,reports=reports,rows=rows,
        prior_manifest='gait_seed/crest/outputs/relay_evidence.json',
        prior_hash=sha(OUT/'relay_evidence.json'),remarks=(
        'New files start at the root containing gait_seed and hand_reach. Reports are under gait_seed/crest/outputs. '
        'The earlier relay dependencies are also required. Archive hashes refer to the original workstation.'))
    dest.write_text(json.dumps(survey,indent=2),encoding='utf8')
    print(dest.name,'files',len(files),'reports',len(reports),'identical arrays',len(rows[main]['digests']))

if __name__=='__main__':
    a=argparse.ArgumentParser()
    for k in ('tag','main','repeat','reference','config'):a.add_argument(k)
    opts=a.parse_args()
    verify(**vars(opts))
