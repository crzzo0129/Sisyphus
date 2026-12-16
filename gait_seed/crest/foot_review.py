"""Compare two complete, independently verified runs on the identical hill."""
from relay_full import OUT,get
from relay_verify import open_case
from relay_impact import quantiles,segments
from pathlib import Path
import json,hashlib,argparse,numpy as np

def row(name):
    c=get(name);summary=get(name,'_validated');impact=get(name,'_impact')
    assert summary['passed'] and len(summary['checks'])==23
    assert summary['hashes']['qpos']==impact['qhash']==c['qhash']
    x=np.load(OUT/(name+'.npz'));a=np.load(OUT/(name+'_audit.npz'))
    t=x['t'];f=a['ground_N'][:,:2]
    assert np.array_equal(f,x['sole_metrics'][:,:,0])
    assert hashlib.sha256(x['qpos'].tobytes()).hexdigest()==c['qhash']
    active=a['grade_ball']>=5.
    exchange=(t>=15.48)&(t<29.78)
    phase=x['w_foot'];plan=x['sol'][:,[37,43]]
    small=(phase>1.e-6)&(phase<.05)&exchange[:,None]
    y=f.sum(axis=1);torque=a['actuator_torque']
    m,*_=open_case(name)
    weight=(m.body_mass.sum()-m.body('boulder').mass[0])*np.linalg.norm(m.opt.gravity)
    F=x['F'][:,:2].sum(axis=1)
    vertical=F@(-m.opt.gravity/np.linalg.norm(m.opt.gravity))
    magnitude=np.linalg.norm(F,axis=1)
    work=np.maximum(0.,torque[:-1]*np.diff(x['qpos'][:,7:36],axis=0))
    velocity=x['qvel'][active,6:35]
    delta_command=np.diff(x['ctrl'][active],axis=0)
    actuation={}
    for label,idx in [('legs',slice(0,12)),('waist',slice(12,15)),('arms',slice(15,29))]:
        actuation[label]=dict(abs_joint_speed_rad_s=quantiles(abs(velocity[:,idx])),
             abs_target_increment_rad=quantiles(abs(delta_command[:,idx])),
             max_positive_work_single_2ms_interval_J=float(np.max(np.sum(work[active[:-1],idx],axis=1))))
    core=(t>=19.78)&(t<25.10)
    assert np.max(abs(a['grade_ball'][core]-17.))<1.e-8
    chest=a['chest_N'][core];hand=a['hand_N'][core]
    cap={}
    if 'sole_cap_N' in x:
        maximum=x['sole_cap_N'];mask=maximum>0.
        caps=c['support']
        expected=(phase>1.e-6)&(phase<1.)&((t>=caps['from_s'])&(t<caps['to_s']))[:,None]
        assert np.array_equal(mask,expected)
        assert np.max(abs(maximum[mask]-caps['bias_N']-caps['scale_N']*phase[mask]**caps['exponent']))<1.e-9
        diff=plan[mask]-maximum[mask]
        cap=dict(planned_points=int(mask.sum()),binding=int(np.sum(abs(diff)<.02)),
            max_limit_error_N=float(np.maximum(diff,0.).max()),measured_greater_than_planned_bound=int(np.sum(f[mask]-maximum[mask]>1.)),
            max_positive_deviation_N=float((f[mask]-maximum[mask]).max()))
    def part(window):
        window_f=y[window];peak=int(np.where(window)[0][window_f.argmax()])
        return dict(frames=int(window.sum()),peak_N=float(y[peak]),peak_time_s=float(t[peak]),minimum_N=float(window_f.min()),
            weight_N=float(weight),vertical_max_N=float(vertical[window].max()),vertical_max_in_body_weights=float(vertical[window].max()/weight),
            vertical_mean_N=float(vertical[window].mean()),norm_max_N=float(magnitude[window].max()),
            world_foot_resultant_at_normal_peak_N=F[peak].tolist(),
            support_slip_mm_s=float(1000.*a['sum_force_times_slip'][window,:2].sum()/f[window].sum()),
            impulse_Ns=float(.002*window_f.sum()),mean_N=float(window_f.mean()),
            rms_plan_error_N=float(np.sqrt(np.mean((plan[window]-f[window])**2))),
            mean_abs_ankle_pitch_rad=float(np.mean(abs(x['qpos'][window][:,[11,17]]))),
            peak_leg_Nm=float(np.max(abs(torque[window,:12]))),
            peak_ankle_pitch_Nm=float(np.max(abs(torque[window][:,[4,10]]))),
            positive_leg_work_J=float(work[window[:-1],:12].sum()),positive_total_work_J=float(work[window[:-1]].sum()),
            min_combined_contact_N=float(np.min(a['chest_N'][window]+a['hand_N'][window].sum(axis=1))))
    return dict(name=name,qhash=c['qhash'],physical_peak=impact['loaded_frame_peak'],
        loaded=part(active),before=part(t<15.48),exchange=part(exchange),after=part((t>=29.78)&active),
        loaded_frame_N=impact['loaded_pair_N'],loaded_half_cycle_peak_N=impact['loaded_half_cycle_peak_N'],
        thresholds_N=impact['loaded_pair_thresholds_N'],window_peaks=impact['maximum_mean_N_for_ms'],
        transfer_metrics=dict(small_planned_weight_samples=int(small.sum()),planned_N=quantiles(plan[small]),
            measured_N=quantiles(f[small]),actual_chest_share=float(chest.sum()/(hand.sum()+chest.sum())),
            torso_pitch_median_deg=float(np.median(a['torso_world_pitch'][core])),
            arm_peak_Nm=float(np.max(abs(torque[core,15:]))),
            shoulder_peak_Nm=float(np.max(abs(torque[core][:,[15,16,17,22,23,24]])))),
        cap=cap,actuation=actuation,
        distal_status={k:summary[k] for k in ['progress_m','height_gain_m','min_joint_rad','min_knee_rad','max_torque_fraction',
            'rollback_mm','max_lateral_mm','min_loaded_body_ball_N','min_sole_pair_N','min_ball_ground_N','chest_duration_s',
            'release_time_s','continuous_stop_s','ball_endpoint_m','terminal_ball_max_mm_s','terminal_base_max_mm_s','actuator_corrections']})

def compare(name,new,previous):
    m0=get(previous);m1=get(new)
    for k in ['hill','scene','crossing','gravity','gait','gains','finish','recovery']:
        assert m0[k]==m1[k],k
    xml=(OUT/(previous+'_scene.xml')).read_bytes()
    assert xml==(OUT/(new+'_scene.xml')).read_bytes()
    u=np.load(OUT/(previous+'.npz'));v=np.load(OUT/(new+'.npz'))
    for key in ['qpos','qvel']:
        assert np.array_equal(u[key][0],v[key][0])
    x,y=row(previous),row(new)
    diffs={k:v for k,v in m1['relay'].items() if m0['relay'][k]!=v}
    def ratio(x,y):return 100.*(float(y)/float(x)-1.)
    changes={'peak_N':ratio(x['loaded']['peak_N'],y['loaded']['peak_N']),
             'step_peak_p95_N':ratio(x['loaded_half_cycle_peak_N']['95'],y['loaded_half_cycle_peak_N']['95']),
             'frame_p999_N':ratio(x['loaded_frame_N']['99.9'],y['loaded_frame_N']['99.9'])}
    changes.update({k:ratio(x['loaded'][k],y['loaded'][k]) for k in ('vertical_max_N','vertical_mean_N','norm_max_N','support_slip_mm_s','impulse_Ns','mean_N','rms_plan_error_N','positive_leg_work_J','positive_total_work_J')})
    out=OUT/(name+'.json')
    if out.exists():raise FileExistsError(out)
    report=dict(scene_sha256=hashlib.sha256(xml).hexdigest(),identical_start=True,changed_relay_settings=diffs,
        support_options=m1['support'],before=x,after=y,relative_change_percent=changes,
        notes='All peaks use unsmoothed original physics samples. Windows are supplementary. Planned forces use controller-local z. Measured forces are normal to each local contact. Positive work sums torque times measured joint travel when positive, excluding the final missing interval.')
    out.write_text(json.dumps(report,indent=2),encoding='utf8')
    print(name,changes)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('new');p.add_argument('previous')
    a=p.parse_args();compare(a.name,a.new,a.previous)
