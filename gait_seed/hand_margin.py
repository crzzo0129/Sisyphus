"""17-degree position-only steering with more planned load at the first handover."""
import argparse,json
from dataclasses import replace
from steep_ablate import cases
from steep import trial,OUT
from steep_robust import run

def train_free(tag,floor,workers,stress,compound):
    base=cases()['position_17']
    variant=replace(base,low_force=floor)
    if (OUT/(tag+'.npz')).exists():raise FileExistsError('Choose a new output tag.')
    _,_,r=trial((tag,variant,False,None,True,1))
    if r['max_extra_N']>1.e-5 or r['limit_margin_rad']<=0. or r['delta_x_m']<6. or r['end_speed']>.01:
        raise RuntimeError('Nominal case failed, keep the raw trace for inspection.')
    if stress:run(tag,'load',tag+'_load',workers=workers)
    if compound:run(tag,'compound',tag+'_compound',workers=workers)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('--floor',type=float,default=36.)
    p.add_argument('--workers',type=int,default=1);p.add_argument('--stress',action='store_true')
    p.add_argument('--compound',action='store_true')
    a=p.parse_args()
    train_free(a.tag,a.floor,a.workers,a.stress,a.compound)
