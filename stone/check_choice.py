"""Check the two recorded sensor-replay cases and score a development grid."""
import csv,json
from pathlib import Path
from .push_metrics import endpoints

ROOT=Path(__file__).parent/'experiments'/'choice'


def score(path,threshold):
    cases={}
    for r in csv.DictReader(path.open()):
        key=tuple(r[k] for k in ('checkpoint','mass','rolling_mm','hull_facets','reserve','shoe_mu','seed'))
        row=cases.setdefault(key,{})
        b=int(r['branch'])
        assert b in (0,1) and b not in row
        row[b]=r
    n=[0]*4
    count=0
    for c in cases.values():
        a,b=c[0],c[1]
        assert a['shoulder_rms']==b['shoulder_rms']
        h=int(float(a['shoulder_rms'] or 1.)<threshold)
        count+=h
        x,y=(endpoints(r)['task_ok'] for r in (a,b))
        n=[i+int(u) for i,u in zip(n,[x,y,(x,y)[h],x or y])]
    print(path.name,len(cases),threshold,'hands selected',count,'chest hands gate either',*n)
    return n


def check():
    a,b=[json.loads((ROOT/(k+'.json')).read_text()) for k in ('p18light','p18firm')]
    assert a['actor_export_sha256']==b['actor_export_sha256']
    for i,r in enumerate((a,b)):
        d=r['decision'];s=r['sensors'];z=r['checks']
        assert d['tick']==760 and d['window_s']==1.52 and d['threshold']==.55
        assert int(d['max_fraction']<d['threshold'])==1-i==s['branch']==d['branch']
        assert s['ticks']==4505 and s['peak_ctrl_error']==0. and s['ratio']==d['max_fraction']
        assert z['delivery'] and z['passed'] and r['mesh']['passed']
        assert z['qhash']==r['mesh']['qpos_sha256']
        print(r['mass'],d['mode'],d['max_fraction'],z['center_path_m'],z['chest_s'])
    assert score(ROOT/'full_grid.csv',.5)==[111,118,111,125]
    score(ROOT/'full_grid.csv',.55)
    score(ROOT/'sensor_grid.csv',.55)
    gap=json.loads((ROOT/'gap.json').read_text())
    assert gap['samples'][4]['normal_N']==0. and gap['samples'][4]['contact_count']==0
    assert all(t['without_robot_contacts']==int(t['dt_ms']==2.) for t in gap['local_replays'])


if __name__=='__main__':check()
