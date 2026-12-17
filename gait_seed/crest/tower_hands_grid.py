"""No-checkpoint parallel screens for the same-hardware palm comparator."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse,json,multiprocessing as mp,traceback,time,copy
from pathlib import Path
from tower_palms import OUT,setup,integrate,stats,np

def configs():
    return [
        {},dict(capture=False),dict(longitudinal=.25),dict(longitudinal=.5),
        dict(longitudinal=.75),dict(longitudinal=1.),dict(fore_trim=.010),dict(fore_trim=-.010),
        dict(lateral=-.65),dict(lateral=.50),dict(increase=-1.),dict(shift_z=-.008),
        dict(longitudinal=.75,lateral=-.65),dict(longitudinal=.75,shift_z=-.008),
        dict(longitudinal=1.,lateral=-.65,shift_z=-.006),dict(longitudinal=.5,increase=-1.),
        dict(longitudinal=.5,load=6.),dict(longitudinal=.75,follow=.2),
        dict(longitudinal=.7,lift=.05),dict(longitudinal=.7,shift_x=.01,shift_z=-.008),
        dict(longitudinal=.5,fore_trim=.008,lateral=-.4),dict(longitudinal=1.,fore_trim=.006),
        dict(shift_x=.012,shift_z=-.006),dict(fore_trim=.015,lateral=-.5)]

def variations():
    return [dict(pilot=patch) for patch in configs()]

def one(item):
    tag,cfg,patch,end=item
    start=time.perf_counter()
    try:
        sim,p,f,r,relay,stop,xml,guards=setup(cfg)
        a,reason,bad=integrate(sim,end,quick=True)
        s=stats(sim,a);pair=a['sole_metrics'][:,:,0].sum(axis=1)
        s.update(reason=reason,events=bad,foot_max_N=float(pair.max()),peak_s=float(a['t'][pair.argmax()]))
        mask=(a['t']>=33.)&(a['t']<39.)
        if mask.any():
            upper=a['chest_N']+a['pad_N'].sum(axis=(1,2))
            s.update(upper_min_exit_N=float(upper[mask].min()),exit_weak_t_s=a['t'][mask&(upper<10.)][:10].tolist())
        good=bool(reason=='complete' and abs(s['end_s']-end)<.002 and s['min_joint_rad']>0. and
            s['leg_min_rad']>.15 and s['min_combined_N']>=10. and s['min_foot_N']>10.
            and s['chest_max_N']<1.e-6 and s['unexpected_N']<1.e-5 and s['maximum_torque_fraction']<1.-1.e-8 and
            s['rollback_mm']<20. and s['max_lateral_ball_m']<.1)
        row=dict(name=tag,preliminary=good,patch=patch,score=s)
    except Exception:
        row=dict(name=tag,preliminary=False,patch=patch,error=traceback.format_exc())
    row['wall_s']=time.perf_counter()-start
    (OUT/(tag+'_screen.json')).write_text(json.dumps(row,indent=2),encoding='utf8')
    return row

def screen(tag,config,workers=1,end=42.5,first=0,last=24):
    cfg=json.loads(config.read_text(encoding='utf8'))
    OUT.mkdir(exist_ok=True)
    assert 0<=first<last<=24 and 1<=workers<=24 and end>15.
    tasks=[]
    for j,change in enumerate(variations()):
        if not first<=j<last:continue
        c=copy.deepcopy(cfg)
        for group,parts in change.items():c[group]=parts.copy()
        name=tag+f'_{j:02d}'
        p=OUT/(name+'_config.json')
        if p.exists() or (OUT/(name+'_screen.json')).exists():raise FileExistsError(name)
        tasks.append((name,c,change,end))
    rows=[]
    with (OUT/(tag+'.jsonl')).open('x',encoding='utf8') as out:
        for n,c,_,_ in tasks:
            (OUT/(n+'_config.json')).write_text(json.dumps(c,indent=2),encoding='utf8')
        with mp.get_context('spawn').Pool(min(workers,len(tasks))) as pool:
            for row in pool.imap_unordered(one,tasks):
                rows.append(row)
                out.write(json.dumps(row)+'\n');out.flush()
                print(row['name'],row['preliminary'],*[round(row.get('score',{}).get(k,-1.),5) for k in
                   ('end_s','min_combined_N','min_foot_N','min_joint_rad','leg_min_rad','max_lateral_ball_m','foot_max_N','chest_max_N')],
                   row.get('error',''),flush=True)
    print('PRELIMINARY ONLY',sorted(r['name'] for r in rows if r['preliminary']),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('--config',type=Path,required=True)
    p.add_argument('--workers',type=int,default=1);p.add_argument('--end',type=float,default=42.5)
    p.add_argument('--first',type=int,default=0);p.add_argument('--last',type=int,default=24)
    screen(**vars(p.parse_args()))
