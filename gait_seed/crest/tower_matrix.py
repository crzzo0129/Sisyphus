"""Independent static-start long slopes, including all failed candidates."""
import json, os, contextlib, argparse, traceback, re
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from tower_extend import stretch

def one(job):
    tag,src,n=job
    from tower_suite import suite,OUT
    cfg=stretch(src,n)
    cfgfile=OUT/(tag+'_entry.json')
    row=dict(tag=tag,source=src.name,cycles=n,straight_m=round(cfg['relay']['peak']-5.35,5),valid=False)
    with cfgfile.open('x',encoding='utf8') as stream:json.dump(cfg,stream,indent=2)
    with (OUT/(tag+'.log')).open('x',encoding='utf8') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
        try:
            suite(tag,cfgfile,diagnostic=True)
            row['valid']=True
        except Exception as exc:
            row['message']=str(exc)[:250]
            traceback.print_exc()
        for key in ('','_validated','_straight'):
            p=OUT/(tag+key+'.json')
            if not p.exists():continue
            info=json.loads(p.read_text(encoding='utf8'))
            if not key:row['reason']=info['reason']
            if key=='_validated':
                row['passes']=sum(map(bool,info['checks'].values()))
                row['failed']=[k for k,v in info['checks'].items() if not v]
            if key=='_straight':row['simultaneous']=info['rows'][0]
    return row

def main():
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('references',type=Path,nargs='+')
    p.add_argument('--cycles',type=int,nargs='+',default=[16,20,24])
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    assert re.fullmatch('[a-z0-9_]+',a.tag) and 1<=a.workers<=24
    out=Path(__file__).resolve().parent/'outputs'
    out.mkdir(exist_ok=True)
    jobs=[(f'{a.tag}_{i:02d}_{n:02d}',src,n) for (i,src),n in product(enumerate(a.references),a.cycles)]
    for _,src,n in jobs:stretch(src,n)
    with (out/(a.tag+'.jsonl')).open('x',encoding='utf8') as fp,ProcessPoolExecutor(max_workers=min(a.workers,len(jobs))) as pool:
        futures=[pool.submit(one,job) for job in jobs]
        for f in as_completed(futures):
            s=f.result()
            fp.write(json.dumps(s)+'\n')
            fp.flush()
            print(s['tag'],s['valid'],s.get('reason'),s.get('passes'),s.get('failed'),s.get('message',''),flush=True)
    print('finished',len(jobs),flush=True)

if __name__=='__main__':main()
