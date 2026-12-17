"""From-rest run of the compact public controller against local source arrays.

The controller and the XML are built from the recipe only. A retained raw
trajectory is read *after* the new run, to compare bytes. For a fresh run
without local archives use palm_tower.py directly.
"""
from palm_tower import setup,integrate
from grade_archive import HERE,OUT,get,packed,sha
import numpy as np
import argparse,json

def reproduce(name):
    path=HERE/('tower19x.json' if name=='plain19x' else name+'.json')
    cfg=json.loads(path.read_text(encoding='utf8'))
    sim,p,f,r,relay,stop,xml,guards=setup(cfg)
    a,reason,bad=integrate(sim,None)
    meta=get(name);other=np.load(OUT/(name+'.npz'))
    assert meta['reason']==reason and bad==meta['events']
    assert xml==(OUT/(name+'_scene.xml')).read_text(encoding='utf8')
    assert set(a)==set(other.files)-{'meta'}
    hashes={k:packed(v) for k,v in sorted(a.items())}
    for k,digest in hashes.items():
        assert digest==packed(other[k]),(name,k)
    assert hashes['qpos']==meta['qhash']
    print(name,reason,len(hashes),len(a['t']),'all arrays byte-identical',flush=True)
    return dict(name=name,reason=reason,frames=len(a['t']),hashes=hashes,
        recipe=path.name,recipe_sha256=sha(path),script_sha256=sha(HERE/'palm_tower.py'))

def run(tag,names):
    path=OUT/(tag+'.json')
    if path.exists():raise FileExistsError(path)
    result=dict(rows=[reproduce(n) for n in names])
    path.write_text(json.dumps(result,indent=2),encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('names',nargs='+')
    run(**vars(p.parse_args()))
