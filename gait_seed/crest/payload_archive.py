"""Check public evidence for the named 35 kg trials against the raw exports."""
from pathlib import Path
from relay_full import get,OUT
import argparse,hashlib,json,numpy as np

HERE=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def verify(tag,accepted,controls):
    out=OUT/(tag+'.json')
    if out.exists():raise FileExistsError(out)
    for prior in ('pressure_evidence','rise_evidence'):
        for key,digest in get(prior)['files'].items():assert sha(HERE.parents[1]/key)==digest
    src=['PAYLOAD35.md','payload_run.py','payload_control.py','payload_pair.py',
         'load_audit.py','seam_layout.py','payload_archive.py']
    reports={};rows={}
    def report(key):
        file=OUT/(key+'.json')
        v=file.read_bytes()
        assert b'Users' not in v and b'/inspire' not in v
        reports[file.name]=sha(file)
        return get(key)
    main=accepted[0]
    cases=['crest35a','crest35b',*accepted,*controls]
    terrain={}
    base=json.loads((HERE/'payload35a.json').read_text(encoding='utf8'))
    for name in cases:
        meta=get(name)
        cfg_name='payload35'+(main if name in controls else name)[-1]+'.json'
        if cfg_name not in src:src.append(cfg_name)
        cfg=json.loads((HERE/cfg_name).read_text(encoding='utf8'))
        if name in accepted:
            params=json.loads(json.dumps(cfg))
            apex=params['relay']['peak'];params['relay']['peak']=base['relay']['peak']
            assert params==base
            terrain[name]=dict(apex_m=apex,relative_to='crest35a',only_changed_parameter='relay.peak')
        for k in ('relay','support','offsets','preload','initial','stop_delay_cycles'):
            assert meta.get(k)==cfg.get(k),k
        assert meta.get('late_balance')==cfg['recovery']
        assert bool(meta.get('palms_only'))==(name in controls)
        assert cfg['informed'] and cfg['mass']==meta['nominal_mass']==meta['scene']['mass']==35.
        raw_path=OUT/(name+'.npz');a=np.load(raw_path)
        dig={k:hashlib.sha256(a[k].tobytes()).hexdigest() for k in sorted(set(a.files)-{'meta'})}
        q=dig['qpos']
        assert meta['qhash']==q
        audit=report(name+'_audit')
        assert audit['qpos_sha256']==q and audit['checks']['actual_replay'] and audit['checks']['no_external_support']
        row=dict(hashes=dig,raw_sha256=sha(raw_path),audit_passed=audit['passed'],failure_reasons=[k for k,b in audit['checks'].items() if not b])
        rows[name]=row
        if name in controls and not audit['passed']:
            print(name,'incomplete comparator',audit['duration_s'],flush=True)
            continue
        v=report(name+'_validated')
        for key in v['hashes']:assert dig[key]==v['hashes'][key]
        assert len(v['checks'])==23 and v['mass_kg']==35. and abs(v['grades'][1]-17.)<1.e-7
        for suffix,field in [('_raw','qpos_sha256'),('_outcome','qhash'),('_impact','qhash'),('_rolling','qhash')]:
            assert report(name+suffix)[field]==q
        row.update(full_passed=v['passed'],failed_full_checks=[k for k,b in v['checks'].items() if not b])
        if name.startswith('crest'):
            axis=report('axis35'+name[-1])
            assert axis['qhash']==q
            assert axis['count_loaded']==sum(audit['normal_error_over_2deg'])
        if name in accepted:assert v['passed'] and v['frames']==45810
        if name in ('crest35a','crest35b'):assert row['failed_full_checks']==['correct_normals']
        if v['passed']:
            train=OUT/(name+'_reference_50hz.npz')
            a50=np.load(train);mi=report(name+'_reference_50hz')
            assert mi['qhash']==q
            assert np.array_equal(a50['qpos'],a['qpos'][::10]) and np.array_equal(a50['qvel'],a['qvel'][::10])
            assert np.array_equal(a50['ctrl_substeps'].reshape(-1,29),a['ctrl'])
            assert np.array_equal(a50['action_correction_substeps'].reshape(-1,29),a['pad_delta'])
            row['reference_50hz_sha256']=sha(train)
        print(name,len(dig),row['failed_full_checks'],flush=True)
    key=main[-1]
    assert report('repeat35'+key+'_match')['hashes']==rows[main]['hashes']
    assert report(main+'_hz')['qhash']==rows[main]['hashes']['qpos']
    comparison=report('capture_pair35'+key)
    assert set(comparison['cases'])=={main,*controls} and comparison['shared_steps']==7740
    for n,row in comparison['cases'].items():assert row['qhash']==rows[n]['hashes']['qpos']
    palm='capture35'+key
    if palm in controls and rows[palm].get('full_passed'):
        comp=report('matching35'+key)
        posture=report('sag35'+key)
        assert all(comp['same_history'].values())
        for kind,run in [('control',palm),('relay',main)]:
            assert comp[kind]['qhash']==posture['runs'][kind]['qhash']==rows[run]['hashes']['qpos']
    loads=report('forces35'+key)
    assert [r['name'] for r in loads['rows']]==['sharp18a',main]
    for row in loads['rows']:
        assert row['qhash']==get(row['name'],'_validated')['hashes']['qpos']
        assert abs(row['mean_ball_rolling_error_N'])<1.e-6 and row['n']==2660
    files={(HERE/f).relative_to(HERE.parents[1]).as_posix():sha(HERE/f) for f in src}
    out.write_text(json.dumps(dict(files=files,reports=reports,rows=rows,
        included_reference_run=main,accepted=accepted,controls=controls,terrain_variants=terrain,
        prior_manifest='gait_seed/crest/outputs/rise_evidence.json',prior_hash=sha(OUT/'rise_evidence.json'),
        notes='Paths in files are relative to the parent of gait_seed. Reports are under gait_seed/crest/outputs. Zip hashes describe the archived files. Per-array hashes support comparison after same-platform regeneration.'),indent=2),encoding='utf8')
    print(out.name,len(files),len(reports))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('--accepted',nargs='+',required=True)
    p.add_argument('--controls',nargs='+',required=True)
    verify(**vars(p.parse_args()))
