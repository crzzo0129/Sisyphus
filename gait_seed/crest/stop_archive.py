"""Cross-check the recorded stop study against the original measured arrays."""
from pathlib import Path
from run_crest import hashes,OUT
import argparse,hashlib,json,ast
import numpy as np

SOURCES="""README.md STOPPING.md summit.py deck.py drive.py finish.py gesture.py
run_crest.py verify.py raw_audit.py outcome.py teacher.py roll_check.py
braking_cone.py reach_certificate.py loadline.py deck_feedback.py adaptive_reach.py
touchdown.py crest_stress.py adaptive_stop.py run_stop.py stop_sensitivity.py
observer_replay.py compare_stop.py paired_stop.py coast_noise.py touch_stop.py
plateau_limit.py stop_archive.py""".split()
CORE='liveN_00 liveM_01 liveM_02 liveR_03 liveR_04'.split()
OLD='crest17b tilt_mass_00 tilt_mass_01 tilt_roll_02 tilt_roll_03'.split()
FIXED='fixedN_00 fixedN_01 fixedN_02 fixedR_03 fixedR_04'.split()
EXTRA='mixed29_09 mixed29_10 mixed31_11 mixed31_12'.split()

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def source_closure():
    seen=set();result={}
    def visit(file):
        if file in seen:return
        seen.add(file)
        key=file.relative_to(OUT.parent.parent).as_posix()
        src=file.read_text(encoding='utf8')
        result[key]=hashlib.sha256(src.replace('\r\n','\n').encode()).hexdigest()
        if file.suffix=='.md':return
        for n in ast.walk(ast.parse(src)):
            if isinstance(n,ast.ImportFrom):names=[n.module]
            elif isinstance(n,ast.Import):names=[a.name for a in n.names]
            else:continue
            for nm in names:
                for base in (OUT.parent,OUT.parent.parent):
                    path=base/(nm.partition('.')[0]+'.py')
                    if path.is_file():visit(path);break
    for name in SOURCES:visit(OUT.parent/name)
    return result

def read(name,tail=''):
    return json.loads((OUT/(name+tail+'.json')).read_text(encoding='utf8'))

def check(name,full):
    if (OUT/(name+'.json')).exists():raise FileExistsError(name)
    src=source_closure();info={}
    tags=CORE+OLD+FIXED+EXTRA+['bit13','crest18e','heavy32b']
    for tag in tags:
        meta=read(tag);file=OUT/(tag+'.npz');data=np.load(file)
        h=hashes(tag) if full else {'qpos':hashlib.sha256(data['qpos'].tobytes()).hexdigest()}
        assert meta['qhash']==h['qpos']==json.loads(data['meta'].item())['qhash']
        n=int(meta['results']['steps'])
        assert len(data['t'])==n
        valid=tag in CORE+['crest17b','crest18e','heavy32b','tilt_roll_03','tilt_mass_01','fixedR_03','fixedR_04','mixed31_11']
        checked=[]
        if valid:
            audit=read(tag,'_validated')
            assert audit['passed'] and all(audit['checks'].values()) and audit['physics_frames']==n
            assert all(audit['hashes'][k]==v for k,v in h.items())
            for tail,k in [('_audit','qpos_sha256'),('_raw','qpos_sha256'),('_outcome','qhash'),
                            ('_rolling','qhash'),('_reference_50hz','qhash')]:
                v=read(tag,tail);assert v[k]==h['qpos'] and v.get('passed',True)
                checked.append(tail)
        if tag in CORE+['fixedR_03','fixedR_04']:
            for tail,k in [('_cone','certified'),('_reach','all_out_of_reach'),('_observer','passed')]:
                v=read(tag,tail);assert v['qhash']==h['qpos'] and v[k]
                checked.append(tail)
        if tag in CORE:
            v=read(tag,'_coast_noise')
            assert v['qhash']==h['qpos'] and v['n']==256
            checked.append('_coast_noise')
        if tag in FIXED[:3]+['bit13']:
            v=read(tag,'_match')
            assert v['identical'] and v['hashes']==read(v['baseline'],'_validated')['hashes']
            assert all(v['hashes'][k]==value for k,value in h.items())
            checked.append('_match')
        info[tag]=dict(qhash=h['qpos'],frame_count=n,raw_bytes=file.stat().st_size,raw_sha256=digest(file),
                       reports=checked,independently_validated=valid)
        print(tag,n,valid,flush=True)
    for f in ('cross_final','single_audited'):
        for z in read(f)['records']:assert info[z['trace']]['qhash']==z['qhash']
    p=read('matched_5')
    assert len(p['pairs'])==5 and p['adaptive']['zone']==p['fixed']['zone']==5
    for pair in p['pairs']:
        for g in ('adaptive','fixed'):
            z=pair[g];assert info[z['name']]['qhash']==z['hashes']['qpos']
    assert read('no_brake')['qhash']==info['liveN_00']['qhash']
    assert read('slick_material_replay')['passed']
    assert read('slick_material')['qhash']==hashlib.sha256(np.load(OUT/'slick_material.npz')['qpos'].tobytes()).hexdigest()
    st=read('slick_material')
    assert st['scene_sha256']==hashlib.sha256((OUT/'slick_material.xml').read_text(encoding='utf8').encode()).hexdigest()
    report=dict(files=src,checked_all_five_arrays=full,rows=info,
                single_summary=read('single_audited')['summary'],cross_summary=read('cross_final')['summary'],
                matched={k:p[k] for k in ('adaptive','fixed','relative_mae_reduction')},
                active_counterexample=read('slick_material_replay'),passed=True)
    (OUT/(name+'.json')).write_text(json.dumps(report,indent=2),encoding='utf8')
    return report

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('tag')
    arg.add_argument('--full',action='store_true')
    opt=arg.parse_args()
    check(opt.tag,opt.full)
