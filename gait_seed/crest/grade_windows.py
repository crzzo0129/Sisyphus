"""Separate the grade underneath the ball from that underneath loaded feet.

Go back to collision geometry at each recorded pose only for classifying the
terrain patches. All forces and motions below are taken from the independent
500 Hz dynamic replay. No geometry query enters the controller.
"""
from relay_verify import open_case,OUT,mj,np
from relay_full import get
import argparse,json,hashlib

def bounds(mask,dt):
    e=np.diff(np.r_[0,mask.astype(np.int8),0])
    first=np.where(e>0)[0];stop=np.where(e<0)[0]
    row=dict(frames=int(sum(mask)),total_s=dt*int(sum(mask)),bouts=len(first))
    if len(first):
        i=np.argmax(stop-first)
        row.update(first_s=dt*int(first[0]),end_s=dt*int(stop[-1]),
            longest_s=dt*int(stop[i]-first[i]),longest_interval_s=[dt*int(first[i]),dt*int(stop[i])])
    return row

def scan(name):
    m,s,sc,meta,x=open_case(name)
    a=get(name,'_audit');proof=get(name,'_validated')
    q=x['qpos'];t=x['t'];dt=float(m.opt.timestep)
    y=np.load(OUT/(name+'_audit.npz'))
    assert np.array_equal(t,y['t']) and a['checks']['actual_replay']
    assert a['qpos_sha256']==meta['qhash']==proof['hashes']['qpos']
    assert s.g.top=='arc' and 'straight' in s.faces and s.g.high_deg>s.g.initial_deg
    F=y['ground_N'];chest=y['chest_N'];palm=y['hand_N']
    angle=y['contact_grade_deg']
    station=y['ball_station'];expected=(station>=s.lower.end)&(station<s.begin)
    body=y['body_station']
    # The high plane is one named box. Demand that every contact found for
    # each loaded body lies on it. This rejects ambiguous seam frames even
    # if a second, adjacent collision is unloaded.
    terrain={m.geom(k).id:k for k in s.faces}
    ids=[m.geom(k).id for k in ['left_foot','right_foot','ball']]
    code={v:j for j,v in enumerate(ids)}
    d=mj.MjData(m)
    on=np.zeros((len(t),3),bool)
    eps=1.e-8
    for i in np.where((station>=s.lower.end-.30)&(body<=s.begin+.80))[0]:
        d.qpos[:]=q[i];mj.mj_fwdPosition(m,d)
        seen=[set(),set(),set()]
        for c in d.contact:
            if c.geom1 in terrain and c.geom2 in code:
                seen[code[c.geom2]].add(terrain[c.geom1])
            elif c.geom2 in terrain and c.geom1 in code:
                seen[code[c.geom1]].add(terrain[c.geom2])
        for j,faces in enumerate(seen):
            on[i,j]=faces=={'straight'} and F[i,j]>eps
    on &= np.abs(angle-s.g.high_deg)<1.e-5
    load=F[:,:2]>eps
    legs=(F[:,:2].sum(axis=1)>10.)&np.all(on[:,:2]|(~load),axis=1)
    ball=expected & on[:,2] & (F[:,2]>10.)
    overlap=ball&legs
    assert np.any(ball) and np.any(legs)
    for j in range(3):
        k=on[:,j]
        assert abs(angle[k,j]-s.g.high_deg).max()<1.e-4
    def segment(mask):
        result=bounds(mask,dt)
        if not result['frames']:return result
        w=F[mask,:2]
        foot=angle[mask,:2]
        weighted=np.sum(w*foot,axis=1)/np.maximum(eps,w.sum(axis=1))
        upper=chest[mask]+palm[mask].sum(axis=1)
        result.update(min_sole_pair_N=float(w.sum(axis=1).min()),min_upper_N=float(upper.min()),
           max_foot_pair_N=float(w.sum(axis=1).max()),mean_chest_N=float(chest[mask].mean()),
           chest_share=float(chest[mask].sum()/max(eps,upper.sum())),
           chest_over_10_N_s=float(dt*np.sum(chest[mask]>10.)),
           ball_grade_min_max_deg=[float(angle[mask,2].min()),float(angle[mask,2].max())],
           sole_grade_min_max_deg=[float(foot[w>5.].min()),float(foot[w>5.].max())],
           foot_pair_weighted_grade_deg=[float(weighted.min()),float(weighted.mean()),float(weighted.max())],
           contact_weighted_slip_mm_s=(1.e3*y['sum_force_times_slip'][mask].sum(axis=0)/np.maximum(eps,F[mask].sum(axis=0))).tolist())
        return result
    row=dict(name=name,qhash=meta['qhash'],validated=proof['passed'],angle_deg=s.g.high_deg,
             straight_length_m=s.begin-s.lower.end,ball_center=bounds(expected,dt),
             ball_only_criterion=segment(ball),sole_only_criterion=segment(legs),simultaneous=segment(overlap),
             simultaneous_and_chest=segment(overlap&(chest>10.)))
    print(name,[(key,row[key]['total_s']) for key in ('ball_center','ball_only_criterion','sole_only_criterion','simultaneous','simultaneous_and_chest')])
    return row

def compare(first,second):
    a=np.load(OUT/(first+'.npz'));b=np.load(OUT/(second+'.npz'))
    assert (OUT/(first+'_scene.xml')).read_bytes()==(OUT/(second+'_scene.xml')).read_bytes()
    assert np.array_equal(a['t'],b['t'])
    result={}
    for key in ('ctrl','qpos','qvel','pad_delta','chest_N','pad_N','sole_metrics'):
        x=a[key];y=b[key]
        j=np.where(np.any((x!=y).reshape(len(x),-1),axis=1))[0]
        n=int(j[0]) if len(j) else len(x)
        assert np.array_equal(x[:n],y[:n])
        result[key]=dict(shared=n,first_difference_s=float(a['t'][n]) if len(j) else None,
            prefix_hash=hashlib.sha256(x[:n].tobytes()).hexdigest())
    print(first,second,'same first commands',result['ctrl']['shared'])
    return dict(first=first,second=second,same_xml=True,prefix=result)

def run(tag,names,pairs=None):
    p=OUT/(tag+'.json')
    if p.exists():raise FileExistsError(p)
    values=[scan(name) for name in names]
    contrasts=[compare(*text.split(',')) for text in pairs or []]
    result=dict(rows=values,contrasts=contrasts,notes=[
        'Ball center counts the high straight by station of the surface projection alone.',
        'Ball and foot criteria additionally require contact with the named straight and with no other ground geometry on each loaded body.',
        'If a second geometry is present but carries zero load the same body still fails that conservative test.',
        'The average grade under each qualifying loaded body must additionally match the nominal high straight within 1e-5 degrees.',
        'A foot is loaded above 1e-8 N. Combined normal loads must exceed 10 N for a counted body or foot pair. Single stance is permitted.',
        'Grade for each body is weighted by measured surface normal load. The foot range ignores individual feet under 5 N. The pair includes every load.',
        'Contact-weighted slip is ordered left foot, right foot, sphere. Intervals are half-open.'])
    p.write_text(json.dumps(result,indent=2),encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('names',nargs='+')
    p.add_argument('--pairs',nargs='*')
    run(**vars(p.parse_args()))
