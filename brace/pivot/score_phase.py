"""Check the 2 ms screens, compare paired outcomes and inspect dense replays."""
from pathlib import Path
from collections import Counter
import argparse,json,math

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def screen_issues(r):
    lost=[]
    if r['duration_s']!=69.5:lost.append('tracking')
    if not r['sphere_ground']['accepted']:lost.append('ground')
    if min(r['pressure_min_N']/5.,r['support_min_N']/20.)<1. or r['impulse_extra_Ns']>1e-7 or r['external']:lost.append('support')
    if r['qmargin_rad']<0. or r['torque_fraction']>1.00001:lost.append('limit')
    if r['entry_mm']<400. or r['dual_fraction']<.99:lost.append('entry')
    if r['heading_abs_deg']<174. or min(r['feet_abs_deg'])<170. or r['progress_mm']<3500.:lost.append('progress')
    if r['retreat_mm']>=20.:lost.append('retreat')
    if r['end_speed_mm_s']>5.:lost.append('stop')
    if r['clearance_mm_20ms']<0.:lost.append('clearance')
    if any(p['miss']>0 for p in r['surface'].values()):lost.append('shoulder mesh')
    return lost

def verify(group,mode,rows):
    n={'dev':12,'stress':32,'test':24,'mixed':16,'grid':31}[group]
    if len(rows)!=n or len(set(tuple(r['offsets']) for r in rows))!=n:raise ValueError('Incomplete or repeated conditions')
    for i,r in enumerate(rows):
        if not r['full'] or abs(r['interval_s']-.002)>1e-12:raise ValueError('Unexpected sampling')
        if bool(r['adaptive'])!=(mode!='fixed'):raise ValueError('Wrong controller')
        if (r['estimated'] is None)!=(mode=='fixed'):raise ValueError('Wrong estimator')
        for k in ('phase','scalar'):
            if (r['params']==[k])!=(mode==k):raise ValueError('Wrong map selection')
        if r['external'] or r['sphere_ground']['samples']!=round(r['duration_s']/.002):raise ValueError('Missing contact checks')
        lost=screen_issues(r)
        # The final sphere height is also checked in the simulation. It can
        # only add a ground failure beyond the stored force-sample summary.
        if 'ground' in r['failures'] and 'ground' not in lost:lost.append('ground')
        if set(lost)!=set(r['failures']) or r['success']!=bool(not lost):raise ValueError((group,mode,i,lost))
        if r['success'] and not r['surface']:raise ValueError('Missing shoulder contact')
        for field in ('progress_mm','retreat_mm','torque_fraction','qmargin_rad','clearance_mm_20ms','end_speed_mm_s'):
            if not math.isfinite(r[field]):raise ValueError('Nonfinite result')
    valid=[r for r in rows if r['success']]
    return dict(completed=sum(r['duration_s']==69.5 for r in rows),passed=len(valid),
        also_over_6mm=sum(r['clearance_mm_20ms']>=6 for r in valid),
        minimum_joint_margin_rad=min((r['qmargin_rad'] for r in valid),default=None),
        minimum_sphere_floor_N=min((r['sphere_ground']['min_N'] for r in valid),default=None),
        minimum_pressure_N=min((r['pressure_min_N'] for r in valid),default=None),
        maximum_decline_mm=max((r['retreat_mm'] for r in valid),default=None),
        failures=dict(Counter(label for r in rows for label in r['failures'])))

def report(root,group):
    sets={};summary={}
    for mode in ('fixed','static','phase','scalar'):
        path=root/('phase_'+group+'_'+mode+'.json')
        if not path.exists():continue
        rows=sets[mode]=read(path)
        summary[mode]=verify(group,mode,rows)
    for a,b in [('fixed','static'),('static','phase'),('fixed','phase'),('scalar','phase')]:
        if a not in sets or b not in sets:continue
        counts=Counter()
        for x,y in zip(sets[a],sets[b],strict=True):
            if x['offsets']!=y['offsets']:raise ValueError('Unpaired conditions')
            if a=='static' and x['estimated']!=y['estimated']:raise ValueError('Estimator mismatch before adaptation')
            if a=='scalar':
                effective=lambda r:r['estimated'][0]+4.7*r['estimated'][1]
                if abs(effective(x)-effective(y))>1e-10:raise ValueError('Effective load mismatch')
            counts[x['success'],y['success']]+=1
        summary[a+' to '+b]=dict(gained=counts[False,True],lost=counts[True,False],both=counts[True,True],neither=counts[False,False])
    return summary

def audit_paired(root):
    path=root/'phase_episodes.json'
    if not path.exists():return {}
    rows=read(path)
    starts={};report={}
    for key,z in rows.items():
        info=z['observation'];case=tuple(info['ground_truth_offsets'])
        baseline=(info['pre_window_ctrl_sha256'],info['initial_sha256'])
        if case in starts and starts[case]!=baseline:raise ValueError('Unexpected starting state or commands')
        starts[case]=baseline
        if z['external'] or z['replay_max_q_err']>1e-9 or z['replay_max_v_err']>1e-8 or z['replay_max_force_err']>1e-6:
            raise ValueError('Inconsistent replay')
        if z['geometry'] and not z['failures']:
            if z['pairs']!=1582 or z['geometry_stride']!=1 or z['minimum_self_gap'][0]<6.:raise ValueError('Clearance issue')
            if z['global_rollback_mm']>=20. or not z['sphere_ground']['accepted']:raise ValueError('Ground or rollback issue')
            if any(p['stl_contact_fraction']!=1 for p in z['shoulder'].values()):raise ValueError('Shoulder triangle miss')
        report[key]=dict(duration=z['duration'],progress_mm=z['simulation']['sphere_mm'][0],failures=z['failures'])
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',default='cases')
    folder=Path(__file__).resolve().parent/parser.parse_args().folder
    for group in ('stress','test','dev','grid','mixed'):
        results=report(folder,group)
        if results:print(group,json.dumps(results,indent=2))
    episodes=audit_paired(folder)
    if episodes:print('episodes',json.dumps(episodes,indent=2))
