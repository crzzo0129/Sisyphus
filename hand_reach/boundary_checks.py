"""Check reused references, contact coefficients and the first failed test.

Only the first 20 ms need extra contact queries. The main experiment
already integrates each complete sequence twice, first under a feedback
controller, then independently using its saved servo inputs only.
"""
from collections import Counter
import numpy as np
import boundary as B
from fair_events import events
from fair_summary import write_csv
F=B.F
C=F.C
mj=C.mj
ROOT=B.ROOT

def inspect(m,saved,d,state,observation):
    name=observation['trial']
    mode=observation['mode']
    path=ROOT/(name+'.json')
    rec=F.read(path)
    meta=F.read(ROOT/'cert'/path.name)
    assert B.signature(rec)==meta['source'] and mode in meta['verified']
    m.pair_friction[:]=saved;C.physical_cap(m,25)
    expected=B.coeff(m,rec['surface']['condition'])
    assert rec['surface']==expected==meta['surface']
    C.verify_state(m,d,state)
    sample_count=10
    with np.load(F.trace(path,mode)) as file:
        q=file['qpos'][:sample_count];v=file['qvel'][:sample_count];command=file['ctrl'][:sample_count]
    count=Counter();largest=0.;loaded=Counter();cf=np.empty(6)
    assert len(q)==sample_count and rec['lead_ms']>=2*sample_count
    for i in range(sample_count):
        assert np.array_equal(q[i],d.qpos) and np.array_equal(v[i],d.qvel)
        mj.mj_forward(m,d);d.ctrl[:]=command[i];mj.mj_step(m,d)
        for j,contact in enumerate(d.contact):
            names={m.geom(k).name for k in (contact.geom1,contact.geom2)}
            if names&{'left_foot','right_foot'} and any(s.startswith(('floor','grade_')) for s in names):
                key='sole_ground'
            elif 'ball' in names and any(s.startswith(('left_pad_','right_pad_')) for s in names):
                key='palm_ball'
            else:continue
            mj.mj_contactForce(m,d,j,cf)
            if cf[0]<1.e-6:continue
            actual=contact.friction[:2]
            count[key]+=1;loaded[key]+=cf[0]
            error=float(abs(actual-expected[key]).max())
            largest=max(largest,error)
    assert largest<1.e-12 and min(loaded['sole_ground'],loaded['palm_ball'])>1.
    row=events(path,mode,m)
    row.update(condition=rec['surface']['condition'],template=rec['template'],
        passed=rec['branches'][mode]['strict'],failed_checks=' '.join(rec['branches'][mode]['failed_checks']),
        sole_contacts=count['sole_ground'],palm_contacts=count['palm_ball'],sole_mu=expected['sole_ground'],
        palm_mu=expected['palm_ball'],max_contact_mu_error=largest,
        max_replay_error=meta['verified'][mode]['integrator_replay_error'],
        cap_error=meta['verified'][mode]['cap_command_error'],
        soft_error=meta['verified'][mode]['voluntary_command_error'])
    if row['passed']:assert row['cause']=='none'
    return row

def main():
    B.prepare()
    fresh=[r for r in F.read(ROOT/'grid.json') if not r['published_reference']]
    fresh+=[r for r in F.read(ROOT/'sensitivity.json')['rows'] if r['condition']!='base']
    assert len(fresh)==112
    old=B.book()
    prior={(r['lead_ms'],r['mode'],r['cap_Nm'],r['policy']):r for r in old['rows']}
    m=mj.MjModel.from_xml_path(str(C.ROOT_OUT/(C.DEFAULTS[1]+'.xml')))
    d=mj.MjData(m);base=m.pair_friction.copy()
    state=C.load_prefix(C.OUTCAP/'common25.npz')[3]
    assert C.digest(state)==F.SHARED
    output=[];matches=[]
    for r in fresh:
        info=inspect(m,base,d,state,r)
        tag=B.alias(r['template'],r['cap_Nm'])
        key=(r['lead_ms'],r['mode'],r['cap_Nm'],tag)
        if key in prior and r['condition'] in ('early','late'):
            prev=prior[key]
            assert prev['qhash']==r['qhash'] and prev['passed_500']==r['strict']
            matches.append(dict(trial=r['trial'],previous=prev['trial'],mode=r['mode'],qhash=r['qhash']))
        output.append(info)
    record=dict(new_rollouts=len(output),used_earlier_rows=100+60-len(output),overlap=matches,
        max_replay_error=max(z['max_replay_error'] for z in output),
        max_cap_error=max(z['cap_error'] for z in output),max_soft_error=max(z['soft_error'] for z in output),
        max_contact_mu_error=max(z['max_contact_mu_error'] for z in output),
        contact_sample_s=.020,conditions=sorted(set(z['condition'] for z in output)),
        contact_field='mjContact.friction[:2] for loaded contacts, normal force > 1e-6 N')
    print(record)
    F.dump(ROOT/'verification.json',record);write_csv(ROOT/'events_new.csv',output)
if __name__=='__main__':main()
