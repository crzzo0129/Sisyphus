"""Audit a matched constant-count ablation at the same physical settings.

Read the original measured traces. Different stop decisions must have the
same control history up to the instant of choice. Reused validation is
allowed only for byte-identical state, command, contact, time and scene data.
"""
from summit import OUT
from run_crest import hashes
import argparse,hashlib,json
import numpy as np

def read(tag,tail=''):
    return json.loads((OUT/(tag+tail+'.json')).read_text(encoding='utf8'))

def check_report(tag,h):
    if not (OUT/(tag+'_validated.json')).exists():return False
    a=read(tag,'_validated')
    b=read(tag,'_rolling')
    if not (a['hashes']==h and a['passed'] and b['passed']):raise ValueError('Validation mismatch '+tag)
    return True

def info(tag,count):
    m=read(tag)
    r=m['adaptive']
    assert r['target']['fixed']==count
    assert r['choice']['time_s']==65. and r['choice']['observations']==3251
    assert m['nominal_controller']['mass']==30. and m['nominal_controller']['rolling']==.015
    assert r['target']['station']==1.93 and r['target']['tolerance']==.10
    h=hashes(tag)
    assert m['qhash']==h['qpos']
    x=np.load(OUT/(tag+'.npz'))
    signal=np.load(OUT/(tag+'_observed.npz'))
    dt=m['scene']['dt']
    horizon=round(65./dt)
    before={a:hashlib.sha256(x[a][:horizon].tobytes()).hexdigest() for a in h}
    assert np.array_equal(x['t'],np.arange(len(x['t']))*dt)
    assert x['t'][horizon]==65.
    s=signal['t_x_v']
    assert len(s)==3251 and s[-1,0]==65.
    valid=check_report(tag,h)
    score=m['score']
    assert score['finished_and_still'] and score['continuous_screen']
    error=float(1000.*(m['results']['ball_onto_deck_m']-r['target']['station']))
    assert abs(error-r['endpoint_error_mm'])<1e-8
    return dict(name=tag,cycles=r['choice']['final_cycles'],mass_kg=m['scene']['mass'],
        rolling_mm=m['scene']['rolling']*1000.,error_mm=error,in_zone=abs(error)<=100.,
        independently_validated=valid,hashes=h,before_65s=before,
        observation_hash=hashlib.sha256(s.tobytes()).hexdigest(),
        scene_hash=hashlib.sha256((OUT/(tag+'_scene.xml')).read_bytes()).hexdigest(),
        duration_s=float(len(x['t'])*dt))

def compare(name,adaptive,fixed,count=90):
    assert len(adaptive)==len(fixed)>0
    pairs=[]
    for aa,bb in zip(adaptive,fixed):
        a,b=info(aa,0),info(bb,count)
        assert a['independently_validated']
        for k in ('mass_kg','rolling_mm','before_65s','observation_hash','duration_s','scene_hash'):
            if a[k]!=b[k]:raise ValueError(f'Pair {aa} and {bb} has unequal {k}.')
        u,v=read(aa),read(bb)
        for k in ('scene','nominal_controller','hill','crossing','finish','recovery'):
            if u[k]!=v[k]:raise ValueError('Different control or physics settings.')
        assert u['adaptive']['reach']==v['adaptive']['reach']
        assert dict(u['adaptive']['target'],fixed=count)==v['adaptive']['target']
        same=a['hashes']==b['hashes']
        assert same==(a['cycles']==b['cycles']) and b['cycles']==count
        if not (same or b['independently_validated']):raise ValueError('Missing independent validation for '+bb)
        pairs.append(dict(adaptive=a,fixed=b,identical=same,
            absolute_error_reduction_mm=abs(b['error_mm'])-abs(a['error_mm'])))
        print(aa,bb,same,a['error_mm'],b['error_mm'])
    rows={}
    for key in ('adaptive','fixed'):
        err=[abs(r[key]['error_mm']) for r in pairs]
        rows[key]=dict(n=len(err),zone=sum(r[key]['in_zone'] for r in pairs),
            mae_mm=float(np.mean(err)),worst_mm=max(err),independently_validated=sum(r[key]['independently_validated'] for r in pairs))
    rows['relative_mae_reduction']=1.-rows['adaptive']['mae_mm']/rows['fixed']['mae_mm']
    rows['pairs']=pairs
    rows['note']='All rows use the same reach and touchdown guards. Every row has independent physical and coast validation or a byte-identical scene, time, qpos, qvel, control, palm and foot record to its independently validated counterpart.'
    fp=OUT/(name+'.json')
    if fp.exists():raise FileExistsError(name)
    fp.write_text(json.dumps(rows,indent=2),encoding='utf8')
    print(rows['adaptive'],rows['fixed'],rows['relative_mae_reduction'])
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--adaptive',nargs='+',required=True)
    p.add_argument('--fixed',nargs='+',required=True)
    p.add_argument('--count',type=int,default=90)
    a=p.parse_args()
    compare(a.tag,a.adaptive,a.fixed,a.count)
