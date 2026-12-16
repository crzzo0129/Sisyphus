"""Verify a steep run, collect mechanical evidence and compare repeated trials."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'

import argparse,json,hashlib
import numpy as np
from demo import verify
from ramp import OUT
from stl_check import sphere_all
from stl_self import main as self_all
from ball_power import ledger
from posture_balance import summarize

def read(trace,suffix=''):
    return json.loads((OUT/(trace+suffix+'.json')).read_text(encoding='utf8'))

def collect(name,compare=None):
    meta=read(name)
    audit=read(name,'_audit')
    contact=read(name,'_windows')['steady']
    traction=read(name,'_traction')
    replay=read(name,'_replay')
    seams=read(name,'_seams')
    sphere=read(name,'_sphere_stl')
    parts=read(name,'_self_stl')
    energy=read(name,'_energy')
    posture=read(name,'_balance')['windows']
    if compare is not None and read(compare)['qhash']!=meta['qhash']:
        raise ValueError(f'{name} differs from {compare}. Inspect versions and physical metrics.')
    trace=np.load(OUT/(name+'.npz'))
    q=trace['qpos'];n=len(q)
    feet=trace['sole_metrics'][:,:,0].sum(axis=1)
    strong=trace['pad_N'].sum(axis=2).max(axis=1)
    if hashlib.sha256(q.tobytes()).hexdigest()!=meta['qhash']:raise ValueError('qpos hash mismatch.')
    raw_minima={key:min(1000*r['clearance_m'] for r in sphere['sphere_to_mesh'] if key in r['a'])
                for key in ('head','torso','shoulder','elbow','wrist','hip','knee','ankle')}
    files_consistent=bool(sphere['frames']==parts['frames']==replay['replay_steps']==energy['frames']==n and
                          sphere['qpos_sha256']==parts['qpos_sha256']==meta['qhash'] and replay['qhash_match'])
    sel=meta['gait']
    scheduled_duration=2*sel['step_t']*sel['stop_cycle']+sel['start']+sel['ramp']+meta['plan']['hold_s']
    actual_duration=n*meta['scene']['dt']
    r=meta['results']
    checks=dict(
        matching_artifacts=files_consistent,
        full_duration=abs(actual_duration-scheduled_duration)<meta['scene']['dt'],
        no_replay_drift=replay['qpos_max_error']<1.e-8 and replay['qvel_max_error']<1.e-7,
        physical_world=replay['root_joint_free'] and replay['sphere_joint_free'] and replay['applied_force_peak']==0.,
        full_ramp=replay['visited_by_feet']==replay['visited_by_ball']==replay['full_geometry_segments'],
        no_incorrect_contact_normals=seams['inconsistent_geometric_contacts']==0,
        no_unplanned_contacts=audit['other_normal_peak_N']==0. and energy['peak_abs_extra_sphere_wrench']==0.,
        travel_and_stop=replay['center_arc_m']>6. and audit['peak_rollback_m']<.02 and
                        audit['max_abs_y_m']<.1 and audit['final_halfsec_speed_max_mps']<.01,
        continuous_support=min(feet.min(),strong.min(),replay['min_ball_ground_N'])>=10.,
        torque_headroom=energy['saturated_actuator_frames']==0,
        angular_clearance=audit['min_joint_limit_margin_rad']>0. and q[:,[10,16]].min()>.15,
        head_clearance=raw_minima['head']>15.,
        shell_clearance=min(r['clearance_m'] for r in parts['self'].values())>0. and sphere['sphere_clearance_m']>0.,
        energy_balance=abs(energy['corrected_residual_J'])<1.e-5)
    out=dict(trace=name,qpos_sha256=meta['qhash'],physics_steps=n,duration_s=actual_duration,checks={k:bool(v) for k,v in checks.items()},
             controller_hz=1./meta['step_s'],physics_hz=1./meta['scene']['dt'],
             signed_grade_deg=[meta['grade']['initial_deg'],meta['grade']['final_deg']],ball_kg=meta['scene']['mass'],
             ball_center_arc_m=replay['center_arc_m'],height_gain_m=audit['ball_height_gain_m'],
             max_lateral_displacement_mm=1000.*r['max_abs_y_m'],max_rollback_mm=1000.*audit['peak_rollback_m'],
             final_halfsec_speed_max_mm_s=1000.*audit['final_halfsec_speed_max_mps'],
             handoffs=contact['handoff_events'],wide_palm_impulse_fraction=contact['wide_force_fraction'],
             unplanned_swing_palm_impulse_fraction=contact['unplanned_swing_normal_impulse_fraction'],
             walking_palm_slip_mm_s=1000.*contact['slip_weighted_mean_mps'],
             walking_sole_slip_mm_s=1000.*traction['foot_ground_slip_mps_mean'],
             foot_peak_N=float(feet.max()),foot_min_N=float(feet.min()),foot_p99_N=float(np.percentile(feet,99)),
             palm_peak_N=audit['peak_palm_normal_N'],stronger_palm_min_N=float(strong.min()),
             ball_ground_min_N=replay['min_ball_ground_N'],joint_margin_rad=audit['min_joint_limit_margin_rad'],
             knee_min_rad=float(q[:,[10,16]].min()),torque_peak_ratio=energy['maximum_actuator_torque_fraction'],
             sphere_to_raw_mm=raw_minima,raw_self_mm={k:v['clearance_m']*1000 for k,v in parts['self'].items()},
             min_visual_shoe_ground_mm=min(v['clearance_m']*1000 for v in parts['mesh_to_ground'] if 'ankle_roll' in v['a']),
             torso_pitch_world_deg_lower_upper=[posture[k]['torso_world_deg_p05_median_p95'][1] for k in ('approach','upper')],
             upper_com_offset_mm=posture['upper']['com_ahead_of_ground_resultant_mm'],
             upper_hand_moment_predicted_offset_mm=posture['upper']['hand_load_predicted_offset_mm'],
             upper_mean_support_moment_residual_Nm=posture['upper']['mean_moment_residual_Nm'],
             ball_contact_work_J=energy['source_work_J'],ball_rise_energy_J=energy['change_potential_ball_J'],
             mechanical_positive_work_J=energy['joint_positive_work_J'],energy_balance_raw_residual_J=energy['raw_balance_residual_J'])
    out['all_checks']=all(out['checks'].values())
    (OUT/(name+'_validated.json')).write_text(json.dumps(out,indent=2),encoding='utf8')
    print(json.dumps(out,indent=2))
    if not out['all_checks']:raise ValueError([k for k,v in out['checks'].items() if not v])
    return out

def full(name,compare=None):
    verify(name)
    sphere_all(name,verbose=False)
    self_all(name,verbose=False)
    ledger(name)
    summarize(name)
    return collect(name,compare)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('trace')
    p.add_argument('--compare')
    p.add_argument('--collect-only',action='store_true')
    a=p.parse_args()
    (collect if a.collect_only else full)(a.trace,a.compare)
