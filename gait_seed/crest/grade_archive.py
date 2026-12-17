"""Check the 19-degree short high-straight cases and their rejection examples."""
from pathlib import Path
from relay_full import get,OUT
import argparse,hashlib,json,numpy as np

HERE=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def packed(a):return hashlib.sha256(a.tobytes()).hexdigest()

class Archive:
    def __init__(self,prior):
        self.prior=prior
        self.manifest=OUT/(prior+'.json')
        for file,digest in get(prior)['files'].items():
            assert sha(HERE.parents[1]/file)==digest,file
        self.src=[]
        self.reports={}
        self.rows={}

    def report(self,key):
        file=OUT/(key+'.json');v=file.read_bytes()
        assert b'Users' not in v and b'/inspire' not in v
        self.reports[file.name]=sha(file)
        return get(key)

    def record(self,name,expected):
        meta=get(name)
        file=name+'.json'
        cfg=json.loads((HERE/file).read_text(encoding='utf8'))
        self.src.append(file)
        for k in ('relay','support','offsets','preload','initial','stop_delay_cycles'):
            assert meta.get(k)==cfg.get(k),k
        assert meta['late_balance']==cfg['recovery']
        assert not meta.get('palms_only') and cfg['informed'] and cfg['mass']==meta['nominal_mass']==meta['scene']['mass']==30.
        path=OUT/(name+'.npz');d=np.load(path)
        dig={k:packed(d[k]) for k in sorted(set(d.files)-{'meta'})}
        q=dig['qpos'];assert q==meta['qhash']
        audit=self.report(name+'_audit');v=self.report(name+'_validated')
        assert audit['qpos_sha256']==q and audit['checks']['actual_replay'] and audit['checks']['no_external_support']
        for k in v['hashes']:assert dig[k]==v['hashes'][k]
        assert len(v['checks'])==23 and v['mass_kg']==30. and abs(v['grades'][1]-19.)<1.e-7
        assert v['frames']==len(d['t']) and v['controller_hz']==500.
        for suffix,field in [('_raw','qpos_sha256'),('_outcome','qhash'),('_impact','qhash'),('_rolling','qhash')]:
            assert self.report(name+suffix)[field]==q
        axis=self.report(name+'_normals')
        assert axis['qhash']==q and axis['count_loaded']==0
        failed=[k for k,b in v['checks'].items() if not b]
        assert failed==expected and v['passed']==(not expected)
        row=dict(hashes=dig,raw_sha256=sha(path),frames=v['frames'],full_passed=v['passed'],failed_full_checks=failed)
        if v['passed']:
            train=OUT/(name+'_reference_50hz.npz')
            z=np.load(train);mi=self.report(name+'_reference_50hz')
            assert mi['qhash']==q and v['training_samples']*10==v['frames']
            for k in ('qpos','qvel'):assert np.array_equal(z[k],d[k][::10])
            for k,ref in [('ctrl','ctrl_substeps'),('pad_delta','action_correction_substeps')]:
                assert np.array_equal(z[ref].reshape(-1,29),d[k])
            row['reference_50hz_sha256']=sha(train)
        self.rows[name]=row
        print(name,len(dig),v['frames'],failed,flush=True)
        return cfg

    def close(self,tag,**kw):
        p=OUT/(tag+'.json')
        if p.exists():raise FileExistsError(p)
        files={(HERE/f).relative_to(HERE.parents[1]).as_posix():sha(HERE/f) for f in self.src}
        value=dict(files=files,reports=self.reports,rows=self.rows,
            prior_manifest=self.manifest.relative_to(HERE.parents[1]).as_posix(),prior_hash=sha(self.manifest),
            notes='Files are relative to the parent of gait_seed. Reports are under gait_seed/crest/outputs. Zip hashes describe local archives. Compare per-array hashes across same-platform reproductions.',**kw)
        p.write_text(json.dumps(value,indent=2),encoding='utf8')
        print(p.name,len(files),len(self.reports))

def difference(a,b,prefix=''):
    if type(a)==dict and type(b)==dict:
        assert set(a)==set(b)
        r={}
        for key in a:r.update(difference(a[key],b[key],prefix+key+'.'))
        return r
    return {} if a==b else {prefix[:-1]:[a,b]}

def verify(tag):
    A=Archive('payload_evidence')
    A.src.extend(['GRADE19.md','grade_archive.py','grade_windows.py','point_gaps.py'])
    names=['sprint19'+k for k in 'abcd']
    cfg={n:A.record(n,f) for n,f in zip(names,[['continuous_loading'],['sole_support'],[],[]])}
    assert all(A.rows[n]['frames']==40490 for n in names)
    m=names[2]
    for n in names:
        assert (OUT/(m+'_scene.xml')).read_bytes()==(OUT/(n+'_scene.xml')).read_bytes()
    delta={}
    exposure=A.report('exposure19')
    target={('a','b'):{'relay.pad_depth'},('b','d'):{'recovery.post_gain'},
            ('b','c'):{'relay.pad_depth','relay.back_gain','relay.after_fwd'}}
    for c in exposure['contrasts']:
        i,j=c['first'],c['second'];changes=difference(cfg[i],cfg[j]);key=(i[-1],j[-1])
        assert set(changes)==target.pop(key)
        a,b=[np.load(OUT/(k+'.npz')) for k in (i,j)]
        for field,proof in c['prefix'].items():
            n=proof['shared']
            x,y=a[field],b[field]
            assert packed(x[:n])==packed(y[:n])==proof['prefix_hash']
            if n<len(x):assert np.any(x[n]!=y[n])
        delta[i+'_to_'+j]=changes
    assert not target
    assert A.report('repeat19c_match')['hashes']==A.rows[m]['hashes']
    assert A.report(m+'_hz')['qhash']==A.rows[m]['hashes']['qpos']
    gaps=A.report('windows19')
    assert [r['name'] for r in gaps['rows']]==names
    for v,count in zip(gaps['rows'],[2,1,0,0]):
        assert v['qhash']==A.rows[v['name']]['hashes']['qpos'] and len(v['events'])==count
        for event in v['events']:
            field='min_upper_gap_um' if event['body']=='upper' else 'cylinder_gap_um'
            assert event['previous'][field]<0. and event['following'][field]<0.
            assert event['frame'][field]>0. and event['frame']['geometric_contact_count']==0
    loads=A.report('forces19')
    assert [r['name'] for r in loads['rows']]==['sharp18a','crest35c',m]
    assert [r['name'] for r in exposure['rows']]==[m,'sharp18a','crest35c']
    for r in [*loads['rows'],*exposure['rows']]:
        assert r['qhash']==get(r['name'],'_validated')['hashes']['qpos']
    assert exposure['rows'][0]['simultaneous']['frames']==0
    for r in loads['rows']:
        assert abs(r['mean_ball_rolling_error_N'])<1.e-6 and r['n']==1900
        assert r['interval_s']==[19.02,22.82]
    A.close(tag,accepted=names[2:],rejected=names[:2],included_reference_run=m,changes=delta,identical_physics_xml=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag')
    verify(**vars(p.parse_args()))
