"""Paired cycle differences on the fixed window. These are serial samples."""
from relay_full import OUT,get
from relay_verify import open_case
from grade_archive import packed
import numpy as np
import argparse,json

def extract(r):
    name=r['trace'];cfg=get(name);proof=get(name,'_validated')
    x=np.load(OUT/(name+'.npz'));audit=np.load(OUT/(name+'_audit.npz'))
    q=x['qpos'];u=x['tau'];tau=audit['actuator_torque']
    assert packed(q)==proof['hashes']['qpos']==r['qhash'] and proof['passed']
    assert packed(u)==proof['hashes']['tau'] and np.max(abs(u-tau))<1.e-7
    g=np.asarray(cfg['gravity']);up=-g/np.linalg.norm(g)
    t=x['t'];dt=cfg['scene']['dt'];step=round(2*cfg['gait'][0]['step_t']/dt)
    k0=round(r['start_s']/dt)
    assert step==380 and abs(t[k0+step*7]-r['stop_exclusive_s'])<1.e-8
    result=[]
    shoulders=[15,16,17,22,23,24]
    m=open_case(name)[0]
    assert np.all(m.jnt_actfrcrange[1+np.array(shoulders)]==np.array([-25.,25.]))
    for cycle in range(7):
        i=k0+cycle*step;j=i+step
        effort=tau[i:j];dq=np.diff(q[i:j+1,7:36],axis=0)
        pos=np.maximum(effort*dq,0.)
        rise=float(up@(q[j,36:39]-q[i,36:39]))
        result.append(dict(index=cycle,interval_s=[float(t[i]),float(t[j])],rise_m=rise,
             mean_m_s=float(audit['speed_ball'][i:j].mean()),
             shoulder_peak_Nm=float(abs(effort[:,shoulders]).max()),
             shoulder_above_90pct_s=float(dt*np.sum(abs(effort[:,shoulders]).max(axis=1)>22.5)),
             shoulder_above_95pct_s=float(dt*np.sum(abs(effort[:,shoulders]).max(axis=1)>23.75)),
             arm_rms_Nm=float(np.sqrt(np.mean(effort[:,15:]**2))),
             leg_peak_Nm=float(abs(effort[:,:12]).max()),positive_J=float(pos.sum()),
             arm_positive_J=float(pos[:,15:].sum()),leg_positive_J=float(pos[:,:12].sum()),
             positive_per_m_J=float(pos.sum()/rise)))
    assert abs(sum(d['rise_m'] for d in result)-r['height_gain_m'])<1.e-8
    assert abs(sum(d['positive_J'] for d in result)-r['joint_metrics']['all']['positive_J'])<1.e-6
    return result

def run(tag,pair):
    path=OUT/(tag+'.json')
    if path.exists():raise FileExistsError(path)
    record=get(pair)
    assert record['cycles']==7 and all(record['same_history'].values())
    rows={key:extract(record[key]) for key in ('relay','control')}
    result={}
    for m in list(rows['relay'][0])[2:]:
        dx=np.array([a[m]-b[m] for a,b in zip(rows['relay'],rows['control'])])
        result[m]=dict(min=float(dx.min()),max=float(dx.max()),mean=float(dx.mean()),
            relay_lower=int(np.sum(dx<0.)),relay_higher=int(np.sum(dx>0.)))
    sustained={k:{field:float(sum(r[field] for r in values)) for field in (
        'shoulder_above_90pct_s','shoulder_above_95pct_s')} for k,values in rows.items()}
    data=dict(pair=pair,rows=rows,sustained=sustained,qhash={k:record[k]['qhash'] for k in rows},
              relay_minus_control=result,notes='Consecutive gait cycles within two deterministic episodes. Positive work uses measured joint displacement. These are not independent trials.')
    path.write_text(json.dumps(data,indent=2),encoding='utf8')
    print('Relay lower in',[(m,v['relay_lower']) for m,v in result.items()])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('pair')
    run(**vars(p.parse_args()))
