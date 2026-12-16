"""Rebuild finite-horizon feedback from equilibrium knots, replay and independently audit each substep."""
from assist import *
from certify import certify,digest
from contact_surface import check
import argparse

def reproduce(case,geometry=True):
    fixture=json.loads((BASE/'cases'/(case+'.json')).read_text(encoding='utf8'))
    task=Task(**fixture['task'])
    motion=Motion(**fixture['motion'])
    path=fixture['knots']
    projection=fixture['projection']
    if projection['type']=='torso':
        def generator(p,t,mo):
            return fit_shell(p,t,mo,bias=projection['lateral_m'])
    elif projection['type']=='direct':
        generator=curve
    else:raise ValueError('Unknown geometry projection.')
    s=Control(task,path,motion,gen=generator).fit()
    key='run_'+case
    rec=s.simulate(key)
    verify=certify(key,geometry=geometry)
    if geometry:
        verify['loaded_raw_stl_pairs']=check(key)
    verify['digest_match']={f:verify['sha256'][f]==ref for f,ref in fixture['reference_sha256'].items()}
    dump(OUT/(key+'_verified.json'),verify)
    print('Exact trajectory digests:',verify['digest_match'])
    if verify['external'] or verify['replay_max_q_err']>1e-9 or verify['replay_max_v_err']>1e-8:
        raise RuntimeError('Independent open-loop replay did not match.')
    if rec.rep['steps']!=rec.rep['target'] or rec.rep['low_load_fraction']>0 or rec.rep['other_impulses_Ns']:
        raise RuntimeError('Rollout failed the continuous-load test.')
    if not all(verify['digest_match'].values()):
        print('Numerical difference from reference. Check solver build, assets and quantitative metrics.')
    return rec,verify

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cases',nargs='*',default=['upper180'])
    p.add_argument('--fast',action='store_true',help='Skip nonadjacent clearance and raw STL checks only.')
    opts=p.parse_args()
    for case in opts.cases:reproduce(case,not opts.fast)
