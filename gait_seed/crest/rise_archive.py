"""Check high-grade rolling, pressure, force and finite-face reports before sharing."""
from pathlib import Path
from relay_full import get,OUT
import json,hashlib,numpy as np,argparse

ROOT=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def verify(tag,palm=None):
    out=OUT/(tag+'.json')
    if out.exists():raise FileExistsError(out)
    prior=get('pressure_evidence')
    for key,d in prior['files'].items():assert sha(ROOT.parents[1]/key)==d
    src=['RISE18.md','rise18.py','rise_diagnostics.py','axis_check.py','rise_archive.py',
         'rise18a.json','rise18r.json','rise18n.json','push_balance.py']
    reports={};rows={}
    def record(name,suffix=''):
        f=OUT/(name+suffix+'.json')
        assert b'Users' not in f.read_bytes() and b'/inspire' not in f.read_bytes()
        reports[f.name]=sha(f)
        return get(name,suffix)
    regimes=[('sharp18a','rise18a','accepted18'),('soft18r','rise18r','issue18'),
             ('soft18n','rise18n','endface18')]
    if palm:regimes.append((palm,'rise18a',None))
    for name,recipe,details in regimes:
        meta=get(name);config=json.loads((ROOT/(recipe+'.json')).read_text(encoding='utf8'))
        assert meta['relay']==config['relay'] and meta['support']==config['support']
        assert meta.get('stop_delay_cycles',0)==config.get('stop_delay_cycles',0)
        assert bool(meta.get('palms_only',False))==(name==palm)
        data=np.load(OUT/(name+'.npz'))
        digest={k:hashlib.sha256(data[k].tobytes()).hexdigest() for k in sorted(set(data.files)-{'meta'})}
        key=digest['qpos']
        v=record(name,'_validated')
        assert meta['qhash']==key and all(digest[k]==h for k,h in v['hashes'].items())
        assert len(v['checks'])==23 and v['frames']==45050 and v['mass_kg']==30.
        assert abs(v['grades'][1]-18.)<1.e-7
        fail=[k for k,b in v['checks'].items() if not b]
        if name=='sharp18a':assert not fail
        if name in ('soft18n','soft18r'):assert 'correct_normals' in fail
        for suffix,field in [('_audit','qpos_sha256'),('_raw','qpos_sha256'),('_outcome','qhash'),
                             ('_rolling','qhash'),('_impact','qhash')]:
            assert record(name,suffix)[field]==key
        if details:
            test=record(details)
            assert test['qhash']==key
            assert test['count_loaded']==sum(get(name,'_audit')['normal_error_over_2deg'])
        row=dict(hashes=digest,trajectory_sha256=sha(OUT/(name+'.npz')),failures=fail,passed=v['passed'])
        if v['passed']:
            assert record(name,'_reference_50hz')['qhash']==key
            training=np.load(OUT/(name+'_reference_50hz.npz'))
            assert training['ctrl_substeps'].shape==(4505,10,29)
            assert np.array_equal(training['ctrl_substeps'].reshape(-1,29),data['ctrl'])
            assert np.array_equal(training['qpos'],data['qpos'][::10])
            assert np.array_equal(training['qvel'],data['qvel'][::10])
            row['training_sha256']=sha(OUT/(name+'_reference_50hz.npz'))
        rows[name]=row
        print(name,len(digest),v['passed'],fail,flush=True)
    ref=rows['sharp18a']['hashes']
    assert record('repeat18a_match')['hashes']==ref
    assert record('sharp18a_hz')['qhash']==ref['qpos']
    d=record('grade_sensitivity')
    assert d['first']['qhash']==rows['soft18r']['hashes']['qpos'] and d['second']['qhash']==ref['qpos']
    if palm and rows[palm]['passed']:
        z=record('matching_18')
        assert z['control']['qhash']==rows[palm]['hashes']['qpos'] and z['relay']['qhash']==ref['qpos']
        assert all(z['same_history'].values())
        sag=record('sag18')
        for k in ('control','relay'):assert sag['runs'][k]['qhash']==z[k]['qhash']
    files={(ROOT/f).relative_to(ROOT.parents[1]).as_posix():sha(ROOT/f) for f in src}
    info=dict(files=files,reports=reports,rows=rows,prior_manifest='gait_seed/crest/outputs/pressure_evidence.json',
             prior_hash=sha(OUT/'pressure_evidence.json'),
             note='Paths in files are relative to the parent of gait_seed. Reports live in gait_seed/crest/outputs. '
             'Hash checks are tied to the original simulation machine and original experiment names.')
    out.write_text(json.dumps(info,indent=2),encoding='utf8')
    print(out.name,len(files),len(reports))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('--palm')
    verify(**vars(p.parse_args()))
