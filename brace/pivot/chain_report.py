"""Auditable contact timing in an uninterrupted forward integration."""
from turn_control import *
from step_report import segments

GROUPS={
    'left_palm':[f'left_pad_{i}' for i in range(9)],
    'chest':['chest_pad'],
    'right_shoulder':['right_shoulder_roll_link','right_shoulder_yaw_link'],
    'back':['back_guard'],
}

def intervals(t,mask):
    return [[float(t[i]),float(t[j])] for i,j in segments(mask)]

def chain_report(name,save=True):
    with np.load(OUT/(name+'.npz')) as z:
        t,q,v,p,labels,foot=z['t'],z['qpos'],z['qvel'],z['pressure'],list(z['names']),z['foot']
    dt=float(t[1]-t[0])
    ids={k:[labels.index(label) for label in group] for k,group in GROUPS.items()}
    loads={k:p[:,jj].sum(axis=1) for k,jj in ids.items()}
    planned={j for jj in ids.values() for j in jj}
    others={str(labels[i]):float(dt*f.sum()) for i,f in enumerate(p.T) if i not in planned and max(f)>0.}
    keys=list(loads)
    total=p.sum(axis=1)
    by_group={k:dict(peak_N=float(max(f)),impulse_Ns=float(dt*f.sum()),over_5N_s=intervals(t,f>5.)) for k,f in loads.items()}
    overlap={}
    for x,y in zip(keys,keys[1:]):
        mask=(loads[x]>5.)&(loads[y]>5.)
        overlap[x+'-'+y]=dict(milliseconds=float(1e3*dt*mask.sum()),intervals=intervals(t,mask))
    palm=p[:,ids['left_palm']]
    steps=t[:-1]<12.2
    count=(palm[steps]>.25).sum(axis=1)
    portions=foot[~steps,:,2]
    report=dict(initial_ball_m=q[0,36:39],start_speeds=float(np.max(np.abs(v[0]))),groups=by_group,
        simultaneous_over_5N=overlap,unplanned_ball_impulse_Ns=others,
        total_normal_N=[float(total.min()),float(total.mean()),float(total.max())],
        low_5N_steps=int(np.count_nonzero(total<5.)),step_phase_min_palm_patches=int(min(count)),
        all_nine_step_fraction=float(np.mean(count==9)),min_soles_after_turning_N=portions.min(axis=0),
        end_speed_mm_s=float(1e3*np.linalg.norm(v[-1,35:38])))
    if save:dump(OUT/(name+'_handoff.json'),report)
    print(name,'load N',np.round(report['total_normal_N'],2),'palm patches',min(count),'other',others,flush=True)
    print('over 5N',[(k,np.round(obj['over_5N_s'],3)) for k,obj in by_group.items()],flush=True)
    return report

if __name__=='__main__':
    for name in sys.argv[1:]:chain_report(name)
