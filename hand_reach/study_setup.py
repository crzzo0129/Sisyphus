"""Materialize the study from four small recipes in a clean checkout.

Priority is hand_reach/recipes, hand_reach/study_recipes and finally an
existing outputs/transfer recipe. Installed traces are never overwritten.
The normal 'caps' stage needs only the two plateau recipes. 'all' adds
the curve-onset pairs and independent audits for the equal-height study.
"""
import argparse,hashlib,json
from dataclasses import asdict,replace
from pathlib import Path
import grade_driver as G
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=G.ROOT_OUT
PLATEAU=('ramp_chest_15b','grade_hands_15')
EARLY=('early_deg16','early_m32')
FIELDS=('scene','pad','plan','grade','transition','rule')

def source(name):
    for path in (HERE/'recipes',HERE/'study_recipes',ROOT):
        p=path/(name+'.json')
        if p.is_file():
            recipe=json.loads(p.read_text(encoding='utf-8-sig'))
            assert not recipe.get('short') and all(k in recipe for k in FIELDS)
            return p,recipe
    raise FileNotFoundError('Missing recipe '+name+'.json')

def job(name,dest,only_hands=False):
    path,recipe=source(name)
    record=name+('_hands' if only_hands else '')
    prefix=dest/record
    z=prefix.with_suffix('.npz');x=prefix.with_suffix('.xml');j=prefix.with_suffix('.json')
    if only_hands:
        recipe['rule']['only_hands']=True
    if j.is_file():
        old=json.loads(j.read_text(encoding='utf-8-sig'))
        for key in FIELDS:
            if old[key]!=recipe[key]:raise ValueError(f'{record}: existing {key} differs from {path}')
    if all(p.is_file() for p in (z,x,j)):
        with np.load(z) as a:signature=hashlib.sha256(a['qpos'].tobytes()).hexdigest()
        print('Preserved',record,signature,flush=True)
        return signature
    print('Generating',record,'from',path,flush=True)
    p=G.Transition(**recipe['transition'])
    plan=G.ramp.RampPlan(**recipe['plan'])
    grade=G.terrain.Grade(**recipe['grade'])
    config=(G.Scene(**recipe['scene']),G.Pad(**recipe['pad']),p)
    if name in EARLY:
        import bend_motion as B
        c=B.BendRule(**recipe['rule'])
        A,r=B.trial_bend(record,p,c,recipe['switch_source'],short=False,save=False,
            recipe=(plan,grade,config))
    else:
        c=G.Rule(**recipe['rule'])
        A,r=G.drive(record,p,c,short=False,save=False,log=0,plan=plan,grade=grade,config=config)
    assert r['status']=='complete' and r['trigger'],r
    if 'summary' in recipe:
        assert abs(recipe['summary']['trigger']['trigger_s']-r['trigger']['trigger_s'])<1.e-8
        if not only_hands:assert abs(recipe['summary']['travel']-r['travel'])<1.e-6
    xml=G.world_xml(config[0],config[1],p,G.terrain.Surface(grade))
    signature=hashlib.sha256(A['qpos'].tobytes()).hexdigest()
    if z.is_file():
        with np.load(z) as src:
            for k in ('qpos','qvel','ctrl','tau','N'):assert np.array_equal(A[k],src[k]),k
    if x.is_file():assert x.read_text(encoding='utf8')==xml
    if not x.is_file():x.write_text(xml,encoding='utf8')
    if not z.is_file():np.savez_compressed(z,**A)
    if not j.is_file():
        recipe['summary']=r
        j.write_text(json.dumps(recipe,indent=2),encoding='utf8')
    if dest!=ROOT and (ROOT/z.name).is_file():
        with np.load(ROOT/z.name) as original:
            for k in ('qpos','qvel','ctrl','tau','N'):assert np.array_equal(A[k],original[k]),k
        print('All five arrays match the installed trajectory bitwise.',flush=True)
    print('Generated',record,signature,flush=True)
    return signature

def audit():
    from transfer_check import check_motion
    from early_check_pair import run
    anchor=json.loads((ROOT/(PLATEAU[0]+'.json')).read_text(encoding='utf8'))['summary']['touch']
    for i,name in enumerate(PLATEAU):
        if not all((ROOT/(name+'_check.'+k)).exists() for k in ('json','npz')):
            check_motion(name,anchor=anchor if i else None)
    for name in EARLY:
        ready=[name+'_work.json']
        for k in ('_actual','_hands_actual'):
            ready.extend(name+k+end for end in ('.npz','.json','_check.npz','_check.json'))
        if not all((ROOT/k).exists() for k in ready):run(name)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',nargs='?',default='caps',choices=('list','caps','early','all'))
    ap.add_argument('--test-folder',help='A separate single-name folder under outputs for a clean build check.')
    opt=ap.parse_args()
    if opt.stage=='list':
        for name in (*PLATEAU,*EARLY):print(name,source(name)[0])
    else:
        dest=ROOT
        if opt.test_folder:
            part=Path(opt.test_folder)
            if part.name!=opt.test_folder or opt.test_folder in ('.','..','transfer'):
                raise ValueError('Use a different, single folder name')
            dest=ROOT.parent/part
        dest.mkdir(parents=True,exist_ok=True)
        if opt.stage in ('caps','all'):
            for name in PLATEAU:job(name,dest)
        if opt.stage in ('early','all'):
            for name in EARLY:
                job(name,dest)
                job(name,dest,True)
        if opt.stage=='all' and dest==ROOT:audit()
