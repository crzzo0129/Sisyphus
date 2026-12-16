"""Separate the stop, true moving intervals, and upper-grade second departure."""
import argparse,json
from pathlib import Path
import numpy as np
from scene import OUT

def switches(data,begin,end,dt):
    t=data['t'];mask=(t>=begin-1.e-9)&(t<end-1.e-9)
    force=np.maximum(0.,-data['F'][mask,2:,0])
    loads=data['pad_N'][mask].sum(axis=2)
    ratio=force/np.maximum(1.e-6,force.sum(axis=1,keepdims=True))
    who=np.zeros(len(force),dtype=int)
    for i in range(2):who[(ratio[:,i]>=.7)&(force[:,i]>12.)]=i+1
    edges=np.r_[0,1+np.flatnonzero(who[1:]!=who[:-1]),len(who)]
    before=0;previous_end=0;both=[];extra=round(.040/dt)
    for i,j in zip(edges[:-1],edges[1:]):
        if not who[i] or j-i<round(.030/dt):continue
        if before and before!=who[i]:
            window=slice(max(0,previous_end-extra),i+extra)
            both.append(bool(np.any(loads[window].min(axis=1)>10.)))
        before=who[i];previous_end=j
    return dict(start_s=begin,end_s=end,events=len(both),dual_load_events=sum(both))

def analyze(name):
    meta=json.loads((OUT/(name+'.json')).read_text())
    saved=json.loads((OUT/(name+'_pause.json')).read_text())
    sc=meta['scene'];pa=meta['pause'];g=meta['gait']
    data=np.load(OUT/(name+'.npz'))
    t,q,v=data['t'],data['qpos'],data['qvel']
    period=2*g['step_t']
    brake=g['start']+pa['first_cycles']*period
    stopped=brake+g['ramp']
    restart=brake+pa['hold_cycles']*period
    last_brake=restart+pa['final_cycles']*period
    last_stop=last_brake+g['ramp']
    if t[-1]<=last_stop+1.:raise ValueError('Incomplete run.')
    th=np.deg2rad(meta['grade']['final_deg']-meta['grade']['initial_deg'])
    tangent=np.array([np.cos(th),0.,np.sin(th)])
    mass=sc['mass']
    ke=.5*mass*((v[:,35:38]**2).sum(axis=1)+sc['kappa']*sc['R']**2*(v[:,38:]**2).sum(axis=1))
    U=-q[:,36:39]@np.array(meta['gravity'])*mass
    x=q[:,36:39]@tangent
    d=v[:,35:38]@tangent
    p=data['pad_N'].sum(axis=2).max(axis=1)
    f=data['sole_metrics'][:,:,0].sum(axis=1)
    ranges={'settled':(stopped+1.,restart-.05),'departure':(restart,restart+g['ramp']),
            'second_walk':(restart+g['ramp'],last_brake),'regained_height':(restart,last_stop+.25),
            'final_settled':(last_stop+.25,t[-1])}
    report=dict(name=name,scheduled_stop_s=restart-stopped,initial_stopped_s=stopped,restart_s=restart,
                walking_selector='Exclude acceleration, braking, the intermediate pause and final hold.',
                periods={},trial_complete=saved['restart_demonstrated'])
    for label,(a,b) in ranges.items():
        i,j=[int(np.searchsorted(t,x-1.e-10)) for x in (a,b)]
        sl=slice(i,j)
        report['periods'][label]=dict(start_s=float(t[i]),end_s=float(t[j]),
            displacement_m=float(x[j]-x[i]),max_rollback_mm=float(np.max(np.maximum.accumulate(x[sl])-x[sl])*1000.),
            speed_upslope_abs_max_mm_s=float(abs(d[sl]).max()*1000.),
            speed_3d_abs_max_mm_s=float(np.linalg.norm(v[sl,35:38],axis=1).max()*1000.),
            lateral_range_mm=float(np.ptp(q[sl,37])*1000.),kinetic_initial_J=float(ke[i]),
            kinetic_final_J=float(ke[j]),kinetic_max_J=float(ke[sl].max()),rise_J=float(U[j]-U[i]),
            stronger_hand_min_N=float(p[sl].min()),foot_min_N=float(f[sl].min()),
            min_grade_feet=float(data['grade'][sl].min()),min_grade_ball=float(data['grade_ball'][sl].min()))
    moving=((t>=g['start']+g['ramp'])&(t<brake))|((t>=restart+g['ramp'])&(t<last_brake))
    path=OUT/(name+'_contact.npz')
    if path.exists():
        c=np.load(path);N=c['pad_N'][moving].sum(axis=2)
        F=c['foot_N'][moving]
        report['moving_only']=dict(duration_s=float(moving.sum()*sc['dt']),
            wide_palm_fraction=float(np.average(c['wide'][moving],weights=N)),
            sole_slip_mm_s=1000.*float(np.average(c['foot_slip'][moving],weights=F)),
            palm_slip_mm_s=1000.*float(np.average(c['hand_slip'][moving],weights=N)),
            unplanned_hand_fraction=float(np.average(data['w_hand'][moving]<1.e-6,weights=N)))
    report['handoffs']=[switches(data,g['start']+g['ramp'],brake,sc['dt']),
        switches(data,restart+g['ramp'],last_brake,sc['dt'])]
    report['last_halfsec_3d_max_mm_s']=1000.*float(np.max(np.linalg.norm(v[-round(.5/sc['dt']):,35:38],axis=1)))
    rise=report['periods']['regained_height']
    report['start_energy_to_new_potential_ratio']=rise['kinetic_initial_J']/rise['rise_J']
    (OUT/(name+'_pause_analysis.json')).write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');analyze(p.parse_args().name)
