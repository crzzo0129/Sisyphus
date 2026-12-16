"""Physical metrics for steady walking separately from acceleration and hold."""
import argparse,json
from pathlib import Path
import numpy as np
from scene import OUT
from audit import percentile,duration_max

def summarize(name):
    s=dict(np.load(OUT/f'{name}.npz'))
    c=dict(np.load(OUT/f'{name}_contact.npz'))
    if 'meta' in s:
        meta=json.loads(str(s['meta']))
    else:
        meta=json.loads((OUT/(name+'.json')).read_text(encoding='utf8'))
    g=meta['gait']; dt=meta['scene']['dt']
    masks={'whole':np.ones(len(s['t']),bool)}
    steady_start=g['start']+g['ramp']
    end=g['start']+2*g['step_t']*g['stop_cycle'] if g['stop_cycle'] else np.inf
    masks['steady']=(s['t']>=steady_start)&(s['t']<end)
    masks['hold']=s['t']>=end+g['ramp']+.25
    report={}
    for group,mask in masks.items():
        if not np.any(mask):continue
        pad=c['pad_N'][mask]
        normals=pad.sum(axis=2)
        total=normals.sum()
        gap=normals.max(axis=1)<10.
        wh=s['w_hand'][mask]
        swing=wh<1.e-6
        wide=c['wide'][mask]
        slip=c['hand_slip'][mask]
        p=s['qpos'][mask]
        v=s['qvel'][mask]
        F=s['F'][mask]
        foot=c['foot_N'][mask]
        force=np.maximum(0.,-F[:,2:,0])
        ratio=force/np.maximum(1.e-6,force.sum(axis=1)[:,None])
        # Stable dominant-palm runs of at least 30 ms. Compare the end
        # of the preceding run to the start of the new run, with 40 ms
        # margin to include force-sharing on either side of the crossover.
        dominant=np.where((ratio[:,0]>=.7)&(force[:,0]>12),1,0)
        dominant[(ratio[:,1]>=.7)&(force[:,1]>12)]=2
        edges=np.r_[0,np.flatnonzero(dominant[1:]!=dominant[:-1])+1,len(dominant)]
        prev=0;prev_end=0;overlaps=[]
        window=round(.04/dt)
        for i,j in zip(edges[:-1],edges[1:]):
            if not dominant[i] or j-i<round(.030/dt):continue
            if prev and prev!=dominant[i]:
                both=normals[max(0,prev_end-window):min(i+window,len(dominant))].min(axis=1)>10.
                overlaps.append(duration_max(both,dt))
            prev=dominant[i];prev_end=j
        report[group]=dict(
            start_s=s['t'][mask][0],end_s=s['t'][mask][-1]+dt,
            x_m_position_span=float(p[-1,36]-p[0,36]),
            speed_mps=float(v[:,35].mean()),speed_stdev_mps=float(v[:,35].std()),
            torso_pitch_deg_5_50_95=np.percentile(c['torso'][mask],[5,50,95]).tolist(),
            ball_rollback_m=float(np.max(np.maximum.accumulate(p[:,36])-p[:,36])),
            ball_min_N=float(c['ball_floor_N'][mask].min()),
            hand_max_N=float(normals.max()),
            hand_p95_N=percentile(normals,normals,.95),
            hand_mean_N=float(normals.sum(axis=1).mean()),
            handoff_events=len(overlaps),
            events_with_simultaneous_load_over_10N=int(np.sum(np.asarray(overlaps)>0)),
            overlap_longest_run_median_ms=float(np.median(overlaps)*1000) if overlaps else None,
            weak_hands_fraction=float(gap.mean()),weak_hands_longest_ms=duration_max(gap,dt)*1000,
            both_unloaded_fraction=float(np.mean(normals.max(axis=1)<.5)),
            wide_force_fraction=float((normals*wide).sum()/total),
            palm_aim_median_deg=percentile(c['angle'][mask],normals,.50),
            palm_aim_p95_deg=percentile(c['angle'][mask],normals,.95),
            slip_weighted_mean_mps=float((normals*slip).sum()/total),
            slip_weighted_median_mps=percentile(slip,normals,.5),
            slip_weighted_p95_mps=percentile(slip,normals,.95),
            hand_slip_peak_loaded_mps=float(np.max(slip*(normals>10.))),
            unplanned_swing_normal_impulse_fraction=float((normals*swing).sum()/total),
            unplanned_swing_peak_N=float(np.max(normals*swing)),
            foot_slip_weighted_mean_mps=float((c['foot_slip'][mask]*foot).sum()/foot.sum()),
            hand_impulse_left_right_Ns=(normals.sum(axis=0)*dt).tolist())
    (OUT/f'{name}_windows.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report.get('steady',{}),indent=2))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name')
    summarize(p.parse_args().name)
