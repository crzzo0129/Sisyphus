"""Lengthen the 19-degree straight by N reference stride lengths.

The clock for steady-load support stays fixed on the approach. The chest
withdrawal, later foot guard and stop-observation clocks move by N cycles.
Every generated recipe requires a new run and the full validation suite.
"""
from pathlib import Path
import argparse,json

def stretch(config,cycles,offset=0.):
    cfg=json.loads(config.read_text(encoding='utf8'))
    r=cfg['relay'];s=cfg['support']
    assert r['angle']==19. and cfg['mass']==30. and r['peak']>=7.7 and cfg['informed']
    assert int(cycles)==cycles and 0<=cycles<=50 and abs(offset)<.06
    period=.76
    duration=period*cycles
    r['peak']=round(r['peak']+duration*r['climb']+offset,9)
    r['back']+=cycles
    for k in ('to_s','regularize_to_s'):
        s[k]=round(s[k]+duration,9)
    cfg['stop_delay_cycles']+=cycles
    return cfg

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('config',type=Path);p.add_argument('cycles',type=int);p.add_argument('result',type=Path)
    p.add_argument('--offset',type=float,default=0.)
    a=p.parse_args()
    if a.result.exists():raise FileExistsError(a.result)
    c=stretch(a.config,a.cycles,a.offset)
    a.result.write_text(json.dumps(c,indent=2)+'\n',encoding='utf8')
    print(a.result,c['relay']['peak'],c['relay']['back'],c['stop_delay_cycles'])
