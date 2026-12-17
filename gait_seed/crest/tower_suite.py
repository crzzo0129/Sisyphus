"""A standalone long-straight run and its independent validation, in sequence."""
from tower import run,OUT,Path,argparse,json
from relay_full import validate,get
from relay_impact import evaluate as impact
from relay_replay_hz import evaluate as replay_hz
from tower_contact import run as common_interval
from axis_check import diagnose

def suite(tag,config,existing=False,verbose=2000,diagnostic=False):
    cfg=json.loads(config.read_text(encoding='utf8'))
    if existing:
        meta=get(tag)
        for key in ('relay','climb_support','support','offsets','stop_delay_cycles','preload'):
            assert meta[key]==cfg[key],key
        assert meta['late_balance']==cfg['recovery'] and meta['nominal_mass']==cfg['mass']
    else:
        run(tag,cfg,verbose)
        meta=get(tag)
    if meta['reason']!='complete':raise RuntimeError('The full controller did not reach its specified horizon.')
    try:
        proof=validate(tag)
    except RuntimeError:
        if not diagnostic:raise
        proof=get(tag,'_validated')
    print(tag,'checks',sum(proof['checks'].values()),len(proof['checks']),flush=True)
    common_interval(tag+'_straight',[tag],diagnostic=not proof['passed'])
    same=get(tag,'_straight')['rows'][0]
    impact(tag)
    diagnose(tag,tag+'_normals')
    if proof['passed']:replay_hz(tag)
    if not proof['passed'] or not same['multiple_transfers']:
        raise RuntimeError('Kept reports. Either the original checks or the same-plane exchange test failed.')
    print(tag,'complete physics validation and same-plane support exchanges',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('--config',type=Path,required=True)
    p.add_argument('--existing',action='store_true');p.add_argument('--verbose',type=int,default=2000)
    p.add_argument('--diagnostic',action='store_true')
    args=p.parse_args();OUT.mkdir(exist_ok=True)
    suite(**vars(args))
