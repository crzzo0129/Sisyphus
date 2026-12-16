"""Rebuild a complete closed-loop pushing experiment from compact numerical references.

The only inputs are user-supplied G1 assets and a JSON file containing the
optimizer's 9-knot half-gait, two double-support bridges and controller weights.
Feedback gains, commands, simulated motion, contact forces and validation files
are recomputed. No motion state is restored at a segment boundary.
"""
from route_search import route,DYNAMIC,OUT,HERE,XML,MESHDIR
from geometry_check import inspect
from contact_audit import audit_contacts
import numpy as np
import sys,os,json,re,argparse,hashlib

def digest(a):
    return hashlib.sha256(np.asarray(a,dtype='<f8',order='C').tobytes()).hexdigest()

def provision(case,source):
    if not re.fullmatch('[a-z][a-z0-9_]*',case):raise ValueError('Use a case from --list')
    stem='ref_'+case
    spec=source['controller'].copy()
    spec.update(name=stem,bridge=stem)
    cycle=source['periodic']
    p=cycle['plan'].copy()
    p['seed']=stem+'_seed'
    (OUT/(p['seed']+'.json')).write_text(json.dumps(dict(qpos=cycle['seed'])))
    if p['arm_path']:
        p['arm_path']=stem+'_arms'
        np.savez_compressed(DYNAMIC/(p['arm_path']+'.npz'),arms=cycle['arms'])
    np.savez_compressed(DYNAMIC/(stem+'.npz'),plan=json.dumps(p),y=cycle['vector'])
    for part in ('start','stop'):
        np.savez_compressed(DYNAMIC/(stem+'_'+part+'.npz'),**source[part])
    return spec

def run(case,source,geometry=True):
    if not XML.is_file() or not MESHDIR.is_dir():
        raise FileNotFoundError('Set G1_ASSETS to the assets directory containing playground_g1/xmls and unitree_g1/assets')
    spec=provision(case,source)
    out='run_'+case
    if 'acceleration_bias' in spec:
        from phase_bias import rollout
        a,r,z,rec=rollout(spec,out)
    else:
        a,r,z,rec=route(spec,cycles=spec['cycles'],seconds=spec['seconds'],out=out)
    if a.d.time<a.N*a.step-.0001:
        raise RuntimeError('Simulation ended before the hold. Check the engine and original asset versions.')
    guard=audit_contacts(out)
    check=np.load(DYNAMIC/(out+'.npz'),allow_pickle=False)
    digest_matches={k:digest(check[k])==h for k,h in source['digests'].items()}
    observed={k:r[k] for k in source['expected']}
    summary=dict(case=case,expected=source['expected'],observed=observed,digest_matches=digest_matches,
                 replay_max_q_err=guard['max_q_err'],replay_max_v_err=guard['max_v_err'])
    if geometry:summary['geometry']=inspect(out)
    (DYNAMIC/(out+'_verification.json')).write_text(json.dumps(summary,indent=2),encoding='utf8')
    print('Verification',json.dumps(summary,indent=2))
    if max(guard['max_q_err'],guard['max_v_err'])>1e-7:
        raise RuntimeError('Replayed states do not match within 1e-7')
    if not all(digest_matches.values()):
        print('Numerical differences from the reference. Inspect aggregate measures and local replay errors.')
    return summary

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    folder=HERE/'cases'
    choices=sorted(p.stem for p in folder.glob('*.json'))
    ap.add_argument('cases',nargs='*',metavar='case')
    ap.add_argument('--list',action='store_true')
    ap.add_argument('--skip-mesh',action='store_true',help='Skip only the additional sampled triangle-distance audit')
    args=ap.parse_args()
    if not args.cases or args.list:
        print('Available examples:',', '.join(choices))
        raise SystemExit()
    for case in args.cases:
        if case not in choices:ap.error('Unknown case. See --list')
        run(case,json.loads((folder/(case+'.json')).read_text(encoding='utf8')),not args.skip_mesh)
