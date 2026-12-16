"""Check the published local evidence against its original state/force files."""
from relay_full import OUT,get
from relay_path import construct,Relay
from pathlib import Path
import numpy as np
import sys,json,argparse,hashlib

def raw_digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def inventory():
    root=OUT.parents[2]
    construct(Relay(**get('stage17b')['relay']))
    paths=set()
    for mod in tuple(sys.modules.values()):
        src=getattr(mod,'__file__',None)
        if not src:continue
        path=Path(src).resolve()
        if path.is_file() and path.is_relative_to(root):paths.add(path)
    p=Path(__file__).resolve().parent
    paths.update(p/q for q in ['RELAY.md','relay17a.json','relay17b.json','relay17c.json',
        'relay_archive.py','relay_repeat.py','relay_replay_hz.py','relay_study.py','relay_impact.py'])
    paths.add(root/'hand_reach'/'recipes'/'early_deg16.json')
    assert all(q.is_file() for q in paths)
    return {q.relative_to(root).as_posix():digest(q) for q in sorted(paths)}

def check(name):
    out=OUT/(name+'.json')
    if out.exists():raise FileExistsError(out)
    files=inventory(); reports={};rows={}
    def checked(tag):
        path=OUT/(tag+'.json')
        blob=path.read_bytes()
        assert b'Users' not in blob and b'/inspire' not in blob
        reports[path.name]=hashlib.sha256(blob).hexdigest()
        return get(tag)
    history=checked('transfer_normal')
    assert all(history['same_history'].values())
    assert history['cycles']==7 and history['relay']['corrected_steps_window']==0
    actual=checked('stage17b_hz')
    assert all(actual['model_ablation']['equal_to_headed'].values())
    repeat=checked('again17b_match')
    assert repeat['repeat_identical'] and repeat['same_config']
    for tag in ('stage17a','stage17b','stage17c','palm17'):
        data=np.load(OUT/(tag+'.npz'))
        a=checked(tag+'_validated');meta=get(tag)
        h={k:raw_digest(data[k]) for k in sorted(set(data.files)-{'meta'})}
        assert len(data['t'])==a['frames']==41250
        assert all(h[k]==v for k,v in a['hashes'].items())
        assert h['qpos']==meta['qhash']
        errors=[k for k,v in a['checks'].items() if not v]
        assert len(a['checks'])==23 and a['passed']==(tag!='stage17a')
        assert errors==(['continuous_loading'] if tag=='stage17a' else [])
        for suffix,field in (('_audit','qpos_sha256'),('_raw','qpos_sha256'),
                              ('_rolling','qhash'),('_outcome','qhash')):
            assert checked(tag+suffix)[field]==h['qpos']
        if a['passed']:
            teach=np.load(OUT/(tag+'_reference_50hz.npz'))
            assert checked(tag+'_reference_50hz')['qhash']==h['qpos']
            assert np.array_equal(data['qpos'][::10],teach['qpos'])
            assert np.array_equal(data['qvel'][::10],teach['qvel'])
            assert np.array_equal(data['ctrl'],teach['ctrl_substeps'].reshape(-1,29))
        if tag in ('stage17b','palm17'):
            assert history['control' if tag=='palm17' else 'relay']['qhash']==h['qpos']
            assert checked(tag+'_impact')['qhash']==h['qpos']
            assert digest(OUT/(tag+'_scene.xml'))==history['same_xml_hash']
        if tag=='stage17b':
            assert h['qpos']==actual['qhash'] and h==repeat['hashes']
        if tag in ('stage17a','stage17b'):
            other=np.load(OUT/(tag.replace('stage','again')+'.npz'))
            assert all(raw_digest(other[k])==hx for k,hx in h.items())
        rows[tag]=dict(steps=a['frames'],failures=errors,passed=a['passed'],
            trajectory_sha256=digest(OUT/(tag+'.npz')),hashes=h)
        print(tag,len(h),a['passed'],errors,flush=True)
    result=dict(files=files,reports=reports,rows=rows,
        notes='Paths in files start one directory above gait_seed. Reports are in gait_seed/crest/outputs. '
        'These are hashes of the original local run. Regenerate under other names with RELAY.md. '
        'Wall times, scene paths and file hashes can differ across environments.')
    out.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(out.name,len(files),'dependencies and',len(reports),'reports checked.')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive')
    check(p.parse_args().archive)
