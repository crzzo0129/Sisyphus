"""Recompute paired results and validate matched inputs and replay evidence."""
from pathlib import Path
from collections import Counter
import json,math,hashlib,struct,argparse
from score_phase import read,screen_issues

CHALLENGE_HASH='8775bb6574ebe3f28bfbc10586bd2878367888bfd8cfccd41bf2be6749b785de'
HERE=Path(__file__).resolve().parent

def check(x,mode):
    if x['params']!=[mode] or not x['adaptive'] or not x['full']:raise ValueError('Wrong controller')
    fields=('pressure_min_N','support_min_N','qmargin_rad','torque_fraction','clearance_mm_20ms',
            'end_speed_mm_s','retreat_mm','progress_mm','dual_fraction','heading_abs_deg','interval_s')
    values=list(x['estimated'])+list(x['offsets'])+[x[k] for k in fields]
    if not all(map(math.isfinite,values)):raise ValueError('Nonfinite data')
    if x['interval_s']!=.002 or x['external']:raise ValueError('Wrong physics settings')
    if x['sphere_ground']['samples']!=round(x['duration_s']/.002):raise ValueError('Missing pressure samples')
    lost=screen_issues(x)
    if 'ground' in x['failures'] and 'ground' not in lost:lost.append('ground')
    if set(lost)!=set(x['failures']) or bool(lost)==x['success']:raise ValueError('Wrong screen label')
    if x['success'] and not all([
        x['sphere_ground']['samples']==34750,x['sphere_ground']['below_10N']==0,
        x['sphere_ground']['positive_gap_samples']==0,len(x['surface'])==2,
        all(v['n']>0 and v['miss']==0 and v['max_gap_mm']<=0. for v in x['surface'].values())
    ]):raise ValueError('Inconsistent contact evidence')

def compare(old,new,challenge=True):
    n=24 if challenge else 6
    offsets=[tuple(x['offsets']) for x in old]
    if len(old)!=n or len(set(offsets))!=n:raise ValueError('Missing or repeated case')
    digest=hashlib.sha256(b''.join(struct.pack('<3d',*v) for v in offsets)).hexdigest()
    if challenge and digest!=CHALLENGE_HASH:raise ValueError('Wrong set or order')
    counts=Counter();inactive=0
    for i,(a,b) in enumerate(zip(old,new,strict=True)):
        check(a,'phase')
        check(b,'extension')
        if a['estimated']!=b['estimated'] or a['offsets']!=b['offsets']:raise ValueError('Unmatched estimate or condition')
        if a['estimated'][0]+4.7*a['estimated'][1]<=1.20:
            inactive+=1
            if any(a[k]!=b[k] for k in a if k not in ('params',)):raise ValueError('Inactive correction changed the rollout')
        counts[a['success'],b['success']]+=1
    def summarize(rows):
        passed=[x for x in rows if x['success']]
        def minimum(key):return min((x[key] for x in passed),default=None)
        return dict(completed=sum(x['duration_s']==69.50 for x in rows),passes=len(passed),
            over6=sum(x['clearance_mm_20ms']>=6. for x in passed),pressure_N=minimum('pressure_min_N'),
            foot_N=minimum('support_min_N'),margin_rad=minimum('qmargin_rad'),
            minimum_ground_N=min((x['sphere_ground']['min_N'] for x in passed),default=None),
            maximum_rollback_mm=max((x['retreat_mm'] for x in passed),default=None),
            fail_indices=[i for i,x in enumerate(rows) if not x['success']])
    return dict(phase=summarize(old),extended=summarize(new),
        gained=counts[False,True],lost=counts[True,False],both=counts[True,True],neither=counts[False,False],
        inactive=inactive)

def original_review(folder):
    rows=[]
    for key,ids in [('stress',(14,18)),('test',(21,)),('dev',(6,8,11))]:
        d=read(folder/('phase_'+key+'_phase.json'))
        rows.extend([d[i] for i in ids])
    return rows

def audit(episodes):
    summary={};groups={}
    for key,z in episodes.items():
        x=z['observation']
        case=tuple(x['ground_truth_offsets'])
        signature=(x['initial_sha256'],x['pre_window_ctrl_sha256'],x['readings_sha256'],tuple(x['estimated']))
        if case in groups and signature!=groups[case]:raise ValueError('Paired initial conditions/measurements differ')
        groups[case]=signature
        if x['sample_count']!=32 or z['external'] or max(z['replay_max_q_err']/1e-9,z['replay_max_v_err']/1e-8,
              z['replay_max_force_err']/1e-6)>1.:raise ValueError('Failed replay')
        if not z['failures']:
            if z['steps']!=34750 or z['pairs']!=1582 or not z['geometry'] or z['geometry_stride']!=1:
                raise ValueError('Incomplete geometry replay')
            if z['minimum_self_gap'][0]<6. or z['global_rollback_mm']>=20. or not z['sphere_ground']['accepted']:
                raise ValueError('Feasibility limits')
            if any(row['stl_contact_fraction']!=1 for row in z['shoulder'].values()):raise ValueError('Unmatched triangle contact')
        summary[key]=dict(duration=z['duration'],progress_mm=z['simulation']['sphere_mm'][0],failures=z['failures'])
    return summary

def report(root):
    old=read(root/'challenge_phase.json')
    new=read(root/'challenge_extended.json')
    out={'challenge':compare(old,new)}
    if (root/'review_extended.json').is_file():
        out['review']=compare(original_review(HERE/'cases'),read(root/'review_extended.json'),False)
    if (root/'challenge_noisy_phase.json').is_file() and (root/'challenge_noisy_extended.json').is_file():
        out['noise']=compare(read(root/'challenge_noisy_phase.json'),read(root/'challenge_noisy_extended.json'))
    if (root/'extended_episodes.json').is_file():out['audits']=audit(read(root/'extended_episodes.json'))
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',default='cases')
    print(json.dumps(report(HERE/parser.parse_args().folder),indent=2))
