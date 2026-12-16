"""Fixed-window leave-one-out checks. A 30.5 s screen is never a full success."""
from foot_support import OUT,Relay,Support,simulate,replace
from pathlib import Path
import argparse,json

def trial(name,config,drop,end=30.50):
    options=json.loads(config.read_text(encoding='utf8'))
    c=Relay(**options['relay']);s=Support(**options['support'])
    if drop in ('moment','all'):s=replace(s,moment_weight=0.)
    if drop in ('force','all'):s=replace(s,scale_N=0.)
    if drop in ('ankle','all'):
        ref=json.loads((Path(__file__).resolve().parent/'relay17c.json').read_text(encoding='utf8'))
        c=replace(c,ankle_min=ref['ankle_min'],ankle_wn=ref['ankle_wn'])
        s=replace(s,ankle_release_s=0.)
    return simulate(name,c,s,end=end)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('--config',type=Path,required=True)
    p.add_argument('--drop',choices=['force','ankle','moment','all'],required=True)
    p.add_argument('--end',type=float,default=30.5)
    a=p.parse_args();OUT.mkdir(exist_ok=True)
    trial(a.name,a.config,a.drop,a.end)
