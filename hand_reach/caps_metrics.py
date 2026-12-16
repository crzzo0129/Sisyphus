"""Statistics by phase from saved shoulder derating logs.

Report failures as failures. A segment not completed receives no aggregate
load or work comparison. Torque RMS refers to the Euclidean group norm.
"""
from shoulder_report import *
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np

AXES={'shoulder':[15,16,17,22,23,24],'elbow':[18,25],'wrist':[19,20,21,26,27,28],
      'arms':list(range(15,29)),'legs':list(range(12)),'waist':[12,13,14],'all':list(range(29))}
def read(path):return json.loads(path.read_text(encoding='utf8'))
def load_case(packet,mode):
    head=OUTCAP/packet['prefix']
    names=('qpos','qvel','N','t','tau','active_cap','qmargin')
    with np.load(head) as data:
        A={k:data[k] for k in names}
    if packet['gate']:
        part=OUTCAP/(packet['schedule']+'_c%02d_'%packet['cap_Nm']+mode+'.npz')
        with np.load(part) as src:A={k:np.concatenate([A[k],src[k]]) for k in names}
    return A

def one_window(A,start,end):
    if end>A['t'][-1]+1.e-9 or end<=start:return None
    t=A['t'];j=np.flatnonzero((t>=start-1.e-8)&(t<end-1.e-8))
    q=A['qpos'];N=A['N'][j];tau=A['tau'][j];z=A['active_cap'][j]
    dt=t[1]-t[0];dur=dt*len(j)
    v=.5*(A['qvel'][j,6:35]+A['qvel'][j+1,6:35])
    bv=q[j[-1]+1,36:39]-q[j[0],36:39]
    delta=float(bv@np.array([np.cos(np.deg2rad(3.)),0.,np.sin(np.deg2rad(3.))]))
    lower=N[:,3:5].sum(axis=1);upper=N[:,:3].sum(axis=1)
    out=dict(start_s=start,end_s=end,duration_s=dur,advance_m=delta,cruise_mps=delta/dur,
        min_feet_N=float(lower.min()),min_hand_chest_N=float(upper.min()),
        low_foot_ms=float(1.e3*dt*(lower<10.).sum()),air_foot_ms=float(1.e3*dt*(lower<1.e-6).sum()),
        low_hand_chest_ms=float(1.e3*dt*(upper<10.).sum()),min_limit_margin_rad=float(A['qmargin'][j].min()),
        chest_pct=float(100*N[:,2].sum()/max(upper.sum(),1.e-9)),groups={})
    for k,idx in AXES.items():
        force=tau[:,idx]
        power=force*v[:,idx]
        rms=np.sqrt(np.mean(np.sum(force**2,axis=1)))
        positive=np.sum(np.maximum(0.,power))*dt
        out['groups'][k]=dict(peak_Nm=float(abs(force).max()),norm_rms_Nm=float(rms),
            positive_J=float(positive),positive_J_m=float(positive/delta) if delta>.03 else None,
            torque_sq_Nm2s=float(rms*rms*dur))
    use=abs(tau[:,AXES['shoulder']]).max(axis=1)/z
    out.update(shoulder_peak_use_pct=float(use.max()*100.),
        shoulder_at_least_93pct_physical_ms=float(dt*1.e3*np.sum(use>=.93)))
    return out

def periods(t,x):
    mask=(np.asarray(x)<10.)
    changes=np.diff(np.r_[False,mask,False].astype(int))
    beginnings=np.flatnonzero(changes>0)
    ends=np.flatnonzero(changes<0)
    spans=(ends-beginnings)*.002
    return dict(min_N=float(min(x)),under_10_N_ms=float(mask.sum()*2),
        unloaded_ms=float((x<1.e-6).sum()*2),episodes=len(spans),
        longest_ms=1.e3*float(max(spans,default=0.)),
        first_s=float(t[beginnings[0]]) if len(spans) else None)

def entire(A,start):
    t=A['t'];N=A['N']
    m=abs(A['tau'][:,AXES['shoulder']]).max(axis=1)
    limits=A['active_cap']
    j=(t>=start-1.e-9)
    return dict(
        feet=periods(t,N[:,3:5].sum(axis=1)),
        upper=periods(t,N[:,:3].sum(axis=1)),
        ground=periods(t,N[:,5]),
        post_onset_peak_shoulder_Nm=float(m[j].max()) if j.any() else None,
        post_onset_ms=float(j.sum()*2.),
        post_onset_at_least_93pct_ms=float(((m>=.93*limits)&j).sum()*2.),
        post_onset_at_least_999permille_ms=float(((m>=.999*limits)&j).sum()*2.))

def run():
    rows=[];records={}
    for sch in SCHEDULES:
        for cap in CAPS:
            file=OUTCAP/(sch+'_c%02d.json'%cap)
            if not file.is_file():continue
            p=read(file);start=p['gate'].get('trigger_s')
            records[file.stem]={}
            for mode in ('hands','hybrid'):
                entry=p['branches'][mode]
                rec=dict(status='pass' if entry['strict'] else 'quality' if entry['task'] else 'fail')
                a=load_case(p,mode)
                event=0. if sch=='full' else start if sch=='at_gate' else 28.52
                rec['all']=entire(a,event)
                if start is not None:
                    for key,interval in [('approach',(start,28.52)),('eight_cycles',(28.52,34.60)),
                            ('post_gate',(start,37.798)),('post_limit_and_gate',(max(start,event),37.798))]:
                        z=one_window(a,*interval)
                        rec[key]=z
                        if not z:continue
                        groups=z['groups']
                        raw=dict(schedule=sch,cap_Nm=cap,mode=mode,status=rec['status'],window=key)
                        raw.update({k:v for k,v in z.items() if k!='groups'})
                        for group,values in groups.items():
                            raw.update({group+'_'+k:v for k,v in values.items()})
                        rows.append(raw)
                records[file.stem][mode]=rec
    (OUTCAP/'metrics.json').write_text(json.dumps(records,indent=2),encoding='utf8')
    if rows:
        with (OUTCAP/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
            table=csv.DictWriter(f,fieldnames=rows[0].keys())
            table.writeheader();table.writerows(rows)
    return records
if __name__=='__main__':run()
