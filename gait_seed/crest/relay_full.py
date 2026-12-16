"""Full 500 Hz closed-loop run, independent replay, raw-mesh audit and 50 Hz export."""
from relay import Relay, run, OUT
from relay_verify import replay
from relay_mesh import run as mesh
from relay_balance import summarize, inspect_rolling
from relay_teacher import export
from run_crest import hashes
from pathlib import Path
import argparse,json,hashlib
import numpy as np

def get(name,suffix=''):
    return json.loads((OUT/(name+suffix+'.json')).read_text(encoding='utf8'))

def finish(name,compare=None):
    m=get(name);a=get(name,'_audit');b=get(name,'_raw');e=get(name,'_outcome');check=get(name,'_rolling')
    h=hashes(name)
    if not h['qpos']==m['qhash']==a['qpos_sha256']==b['qpos_sha256']==e['qhash']==check['qhash']:
        raise ValueError('Mixed trajectories.')
    trace=np.load(OUT/(name+'.npz'))
    for id in ('chest_N','tau','F_chest_world','M_chest_world','pad_delta'):
        if id in trace:h[id]=hashlib.sha256(trace[id].tobytes()).hexdigest()
    tests=dict(a['checks'],original_mesh_clearance=b['passed'],
               clear_free_release=abs(e['coast_hands_work_J'])<1.e-8 and abs(e['coast_extra_work_J'])<1.e-8 and
                     e['max_abs_grade_in_coast']<1.e-6 and e['stable_below_5mm_s_duration']>1. and
                     e['coast_surface_work_J']<0.,rolling_audit=check['passed'],
               repeated_grips=e['handoffs_before_chest']['events']>=6 and e['handoffs_after_chest']['events']>=6)
    if compare:
        other=np.load(OUT/(compare+'.npz'))
        tests['identical_repeat']=all(digest==hashlib.sha256(other[key].tobytes()).hexdigest() for key,digest in h.items())
    result=dict(name=name,hashes=h,compare=compare,checks=tests,passed=all(tests.values()),
        controller_hz=a['controller_hz'],frames=a['frames'],elapsed=a['duration_s'],
        grades=[a['grade_initial_deg'],a['grade_high_deg'],a['grade_terminal_deg']],
        mass_kg=a['sphere_mass'],radius_m=a['radius'],progress_m=a['progress_m'],height_gain_m=a['height_gain_m'],
        min_joint_rad=a['min_joint_rad'],min_knee_rad=a['min_knee_rad'],max_torque_fraction=a['maximum_torque_fraction'],
        rollback_mm=a['max_roll_back_mm'],max_lateral_mm=a['max_lateral_mm'],
        min_loaded_body_ball_N=a['min_loaded_body_ball_N'],min_sole_pair_N=a['min_sole_pair_N'],min_ball_ground_N=a['min_ground_N'],
        chest_start_s=a['first_chest_10N_s'],chest_end_s=a['last_chest_10N_s'],chest_duration_s=a['duration_chest_10N_s'],
        chest_max_N=a['max_chest_measured_N'],chest_indentation_mm=a['max_chest_indentation_mm'],
        physical_summary={k:a['windows'][k] for k in ('gravity_loaded','chest_core','before_chest','after_chest')},
        rolling_summary={k:check['windows'][k] for k in ('gravity_loaded','chest_core','before_chest','after_chest')},
        before_handoffs=e['handoffs_before_chest'],after_handoffs=e['handoffs_after_chest'],
        min_raw_body_sphere_mm=b['sphere_min_mm'],min_mesh_self_mm=b['self_min_mm'],
        shoe_interval_mm=[[r['lower_bound_mm'],r['witness_distance_mm']] for r in b['shoe']],
        plateau_time_s=a['first_ball_on_deck_s'],both_feet_time_s=a['first_both_feet_fully_on_deck_s'],
        release_time_s=e['first_full_release_s'],continuous_stop_s=e['first_stable_below_5mm_s'],
        ball_endpoint_m=a['center_beyond_deck_m'],footprint_deck_margin_m=a['windows']['terminal']['footprint_min_to_deck_m'],
        terminal_ball_max_mm_s=a['terminal_max_sphere_speed_mm_s'],terminal_base_max_mm_s=a['terminal_max_base_speed_mm_s'],
        terminal_knee_rad=e['final_knee_rad'],terminal_torso_pitch_deg=e['final_torso_pitch_deg'],
        actuator_corrections=int(np.sum(abs(trace['pad_delta']).max(axis=1)>1.e-10)) if 'pad_delta' in trace else 0)
    if result['passed']:
        teach=export(name)
        data=np.load(OUT/(name+'_reference_50hz.npz'))
        assert np.array_equal(data['ctrl_substeps'].reshape(-1,29),trace['ctrl'])
        assert np.array_equal(data['qpos'],trace['qpos'][::10]) and np.array_equal(data['qvel'],trace['qvel'][::10])
        assert teach['excluded_terminal_steps']==0
        result['training_samples']=teach['intervals']
    (OUT/(name+'_validated.json')).write_text(json.dumps(result,indent=2),encoding='utf8')
    print(name,'passed',result['passed'],'failed',[k for k,v in tests.items() if not v])
    if not result['passed']:raise RuntimeError('Diagnostics retained. This sample failed validation.')
    return result

def validate(name,compare=None):
    replay(name)
    mesh(name)
    summarize(name)
    inspect_rolling(name)
    return finish(name,compare)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name')
    p.add_argument('--config',type=Path)
    p.add_argument('--palms-only',action='store_true',help='Keep chest geometry, omit the transfer controller.')
    p.add_argument('--copy',help='Use a recorded configuration to start a fresh episode.')
    p.add_argument('--compare',help='Compare all measured arrays to a separately regenerated episode.')
    mode=p.add_mutually_exclusive_group();mode.add_argument('--trace-only',action='store_true')
    mode.add_argument('--validate-only',action='store_true');mode.add_argument('--collect-only',action='store_true')
    a=p.parse_args()
    if not (a.validate_only or a.collect_only):
        if a.config:cfg=Relay(**json.loads(a.config.read_text(encoding='utf8')))
        elif a.copy:cfg=Relay(**{k:v for k,v in get(a.copy)['relay'].items() if k in vars(Relay())})
        else:p.error('Select a JSON configuration file or a previous trace.')
        OUT.mkdir(exist_ok=True)
        run(a.name,cfg,palms_only=a.palms_only)
    if not a.trace_only:(finish if a.collect_only else validate)(a.name,a.compare)
