"""Audit two-foot reorientation with real controls from a single state at rest."""
from step_sequence import *
from assist import fit_shell
from certify import certify
from contact_surface import check
from step_report import summarize
import argparse

def prepare_one(task,stage):
    if 'reference' in stage:
        src=json.loads((BASE/'cases'/(stage['reference']+'.json')).read_text(encoding='utf8'))
        stage=dict(src,**stage)
    motion=Motion(**stage['motion'])
    pressure=stage.get('projection',{'type':'direct'})
    if pressure['type']=='torso':
        generator=lambda p,t,m:fit_shell(p,t,m,bias=pressure['lateral_m'])
    elif pressure['type']=='direct':generator=curve
    else:raise ValueError('Unknown warm-start projection')
    return StepControl(task,stage['knots'],motion,gen=generator).fit()

def recreate(name,geometry=True):
    case=json.loads((BASE/'cases'/(name+'.json')).read_text(encoding='utf8'))
    task=Task(**case['task'])
    controls=[prepare_one(task,stage) for stage in case['stages']]
    servos=[Servo(**s['landing']) for s in case['stages']]
    combined=join(controls)
    out='run_'+name
    rec=combined.trial(servos,out)
    verification=certify(out,geometry=geometry)
    if geometry:verification['loaded_stl_pairs']=check(out)
    verification['support']=summarize(out)
    verification['digest_match']={key:verification['sha256'][key]==value for key,value in case['reference_sha256'].items()}
    dump(OUT/(out+'_verified.json'),verification)
    print('Exact trajectory digests:',verification['digest_match'])
    if verification['external'] or verification['replay_max_q_err']>1e-9 or verification['replay_max_v_err']>1e-8:
        raise RuntimeError('Independent replay mismatch')
    if rec.rep['steps']!=rec.rep['target'] or rec.rep['low_load_fraction']>0. or rec.rep['other_impulses_Ns']:
        raise RuntimeError('Motion or continuous load failed')
    if not all(verification['digest_match'].values()):print('Check solver versions and asset differences.')
    return rec,verification

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cases',nargs='*',default=['twofeet'])
    p.add_argument('--fast',action='store_true')
    opts=p.parse_args()
    for case in opts.cases:recreate(case,not opts.fast)
