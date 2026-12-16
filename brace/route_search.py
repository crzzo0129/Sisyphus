"""Screen feedback and smoothing parameters, then replay the selected full route."""
from mission import *
from contextlib import redirect_stdout
from io import StringIO

def trial(a,reg,ankle,feet=1.,affine=1.,ball=1.,gauge=0.):
    a.riccati(repeats=1,reg=reg,ankle=ankle,feet=feet,ball=ball)
    with redirect_stdout(StringIO()):z=a.run(a.N*a.step,affine=affine,gauge=gauge)
    q=z['qpos'];v=z['qvel']
    m=a.m
    qj=q[:,7:36]
    limit=np.minimum(qj-m.jnt_range[1:30,0],m.jnt_range[1:30,1]-qj)
    drift=np.linalg.norm(q[-1,36:39]-q[max(0,len(q)-round(1./a.step)),36:39])
    n=len(q);dx=q[-1,36]-q[0,36]
    final=np.linalg.norm(v[-1,35:38])
    back=np.max(np.maximum.accumulate(q[:,36])-q[:,36])
    ymax=np.max(abs(q[:,37]))
    min_q=limit.min()
    du=abs(z['du']).max()
    peak=np.max(abs(z['err'][:,3:6]))
    score=(1-n/a.N)*500.+max(0.,.008-min_q)*1000+drift*1000.+final*350.+back*250.+ymax*100.+du*3.+peak*8.
    return dict(reg=reg,ankle=ankle,feet=feet,affine=affine,ball=ball,gauge=gauge,duration=n*a.step,desired=a.N*a.step,dx=dx,
             min_q=min_q,drift=drift,final=final,back=back,ymax=ymax,du=du,peak=peak,score=score)

def search(name,bridge_name=None,soft=.018,epsilon=2e-7,after=3.2,before=.60,cycles=4,
           grid=None,tag='',dt=.002,show=True,padding=None,refit_padding=False):
    s=Cycle(name,dt=dt).shell(soft)
    a=schedule(s,cycles,before,after,bridge_name=bridge_name)
    if padding and refit_padding:a.padding(**padding)
    linearize_route(a,epsilon)
    if padding and not refit_padding:a.padding(**padding)
    if grid is None:
        grid=[(.35,1.),(.4,5.),(1.,8.),(.8,4.),(1.5,3.),(.2,5.,2.),(1.,8.,1.,.6),(.8,5.,1.,.8,1.7)]
    results=[]
    for values in grid:
        try:
            r=trial(a,*values)
            r.update(name=name,soft=soft,epsilon=epsilon,bridge=bridge_name,before=before,after=after,cycles=cycles,dt=dt)
            if padding:r.update(padding=padding,refit_padding=refit_padding)
            results.append(r)
            if show:
                print(name,values,'%.2f s dx %.3f mg %.3f drift %.2f mm vs %.2f mm/s y %.1f mm score %.2f'%(
                     r['duration'],r['dx'],r['min_q'],r['drift']*1e3,r['final']*1e3,r['ymax']*1e3,r['score']),flush=True)
        except np.linalg.LinAlgError:
            continue
    results.sort(key=lambda r:r['score'])
    if results:
        (DYNAMIC/(name+'_search'+tag+'.json')).write_text(json.dumps(results,indent=2),encoding='utf8')
    return results

def route(spec,cycles=None,seconds=0.,out=None,verify=False):
    s=Cycle(spec['name'],dt=spec['dt']).shell(spec['soft'])
    if cycles is None:cycles=int(math.ceil(3.0/s.shift))
    a=schedule(s,cycles,spec['before'],seconds or spec['after'],bridge_name=spec['bridge'])
    if spec.get('padding') and spec.get('refit_padding'):a.padding(**spec['padding'])
    linearize_route(a,spec['epsilon'])
    if spec.get('padding') and not spec.get('refit_padding'):a.padding(**spec['padding'])
    if spec.get('impratio'):a.m.opt.impratio=spec['impratio']
    a.riccati(repeats=1,**{k:spec[k] for k in ('reg','feet','ball','ankle')})
    r,z,rec=simulate(a,name=out,affine=spec['affine'],gauge=spec.get('gauge',0.))
    if out:
        settings={k:spec[k] for k in ('reg','ankle','feet','affine','ball','name','soft','epsilon','bridge','before','after','dt')}
        settings.update(cycles=cycles,seconds=seconds)
        if 'gauge' in spec:settings['gauge']=spec['gauge']
        if 'impratio' in spec:settings['impratio']=spec['impratio']
        if spec.get('padding'):settings.update(padding=spec['padding'],refit_padding=spec.get('refit_padding',False))
        (DYNAMIC/(out+'_recipe.json')).write_text(json.dumps(settings,indent=2))
    if verify and out:replay(out)
    return a,r,z,rec

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--soft',type=float,default=.018)
    ap.add_argument('--before',type=float,default=.60)
    ap.add_argument('--after',type=float,default=3.2)
    ap.add_argument('--eps',type=float,default=2e-7)
    ap.add_argument('--tag',default='')
    ap.add_argument('--bridge',nargs='+')
    ap.add_argument('--out')
    ap.add_argument('--cycles',type=int)
    ap.add_argument('--spec')
    args=ap.parse_args()
    if args.spec:
        r=json.loads((DYNAMIC/(args.spec+'.json')).read_text())
        if isinstance(r,list):r=r[0]
    else:
        bridge=args.bridge or [args.name+'_b']
        if len(bridge)==1:bridge=bridge[0]
        results=search(args.name,bridge,args.soft,args.eps,args.after,args.before,tag=args.tag)
        r=results[0]
    if args.out:
        count=args.cycles if args.cycles is not None else (r['cycles'] if 'seconds' in r else None)
        a,r,z,rec=route(r,count,seconds=r.get('seconds',0.),out=args.out,verify=True)
