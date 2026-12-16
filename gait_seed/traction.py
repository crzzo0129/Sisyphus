"""Report pressure-weighted slip, transient unloading and sole drift per stance."""
import json,argparse
import numpy as np
from scipy.ndimage import binary_closing
from terrain import OUT
from audit import percentile,duration_max

def traction(name):
    s=dict(np.load(OUT/f'{name}.npz'))
    c=dict(np.load(OUT/f'{name}_contact.npz'))
    meta=json.loads(str(s['meta']))
    dt=meta['scene']['dt'];g=meta['gait'];t=s['t']
    steady=(t>=g['start']+g['ramp'])&(t<g['start']+2*g['step_t']*g['stop_cycle'])
    F=c['foot_N'];v=c['foot_slip'];xyz=c['site_xyz'][:,:2]
    qs=s['qpos'];normal=s['pad_N'].sum(axis=-1)
    intervals=[]
    for side in range(2):
        # Fill only sub-10-ms pressure dropouts while identifying stances.
        # Transient unloading is separately reported on the unfiltered signal.
        mask=binary_closing((F[:,side]>=60.)&steady,structure=np.ones(round(.01/dt),bool))
        edges=np.diff(np.r_[0,mask,0])
        for i,j in zip(np.where(edges==1)[0],np.where(edges==-1)[0]):
            if j-i<round(.12/dt):continue
            delta=xyz[j-1,side]-xyz[i,side]
            intervals.append(dict(foot=side,start_s=float(t[i]),duration_s=(j-i)*dt,
                                  centroid_travel_mm=float(1000*np.linalg.norm(delta)),
                                  delta_world_mm=(delta*1000).tolist(),
                                  pressure_weighted_speed_mps=float(np.average(v[i:j,side],weights=F[i:j,side]))))
    disp=np.array([x['centroid_travel_mm'] for x in intervals])
    w=F[steady];vv=v[steady];fn=F.sum(axis=1)
    info=dict(threshold_N=60.,identified_stances=len(disp),
              toe_center_drift_mm_50_90_99_pct=np.percentile(disp,[50,90,99]).tolist() if len(disp) else [],
              zero_foot_load_frames=int(np.sum(fn<.5)),
              total_foot_load_under_10N_frames=int(np.sum(fn<10.)),
              total_foot_load_under_10N_longest_ms=1000*duration_max(fn<10.,dt),
              peak_total_foot_load_N=float(np.max(fn)),
              foot_ground_slip_mps_mean=float(np.sum(vv*w)/w.sum()),
              foot_ground_slip_mps_50_90_95_99_pct=[percentile(vv,w,p) for p in (.5,.90,.95,.99)],
              foot_ground_impulse_fraction_over_100mm_s=float(np.sum(w*(vv>.1))/w.sum()),
              slip_trajectory_fraction_over_100mm_s=float(np.sum(w*vv*(vv>.1))/np.sum(w*vv)),
              min_stronger_palm_N=float(normal.max(axis=1).min()),
              longest_no_palm_or_foot_10N_s=duration_max((fn<10.)&(normal.max(axis=1)<10.),dt),
              peak_foot_slip_mps=float(np.max(vv*(w>60.))),
              field_note='Drift is the displacement of the sole site during loaded stances including roll and yaw, not pure tangential slip. Contact velocity statistics use the actual MuJoCo contact points.')
    info['sole_center_drift_mm_50_90_99_pct']=info.pop('toe_center_drift_mm_50_90_99_pct')
    print(json.dumps(info,indent=2))
    (OUT/f'{name}_traction.json').write_text(json.dumps(dict(**info,stances=intervals),indent=2),encoding='utf8')
    return info

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name')
    traction(p.parse_args().name)
