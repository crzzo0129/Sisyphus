"""Single-entry replayable crest examples. Run this file from its own directory."""
from gesture import Crossing,variants,poses,fresh
from finish import full
from verify import replay
from raw_audit import run as raw_audit
from teacher import export
from outcome import summarize
from summit import OUT,asdict
import numpy as np
import argparse,hashlib,json

def selected(key):
    if key not in ('17a','17b','18a','18b','18e'):raise KeyError(key)
    high=float(key[:-1]);relax=key.endswith('b')
    p=Crossing(angle=high,climb_speed=1./6.,apex=7.65,bend=4.5,flat=8,
               hold=10.,ccd=1.e-10,plateau_force=36. if key=='18b' else 18.)
    if key=='18e':
        from dataclasses import replace
        p=replace(p,predict=.51,deck_goal=.305)
        relax=True
    finish=1 if high==17. else 0
    return p,finish,11 if relax else None

def generate(name,key):
    p,f,r=selected(key)
    if r is not None:return fresh(name,p,variants('elbow')[f],poses()[r])
    return full(name,p,'elbow',f)

def hashes(name):
    a=np.load(OUT/(name+'.npz'))
    return {k:hashlib.sha256(a[k].tobytes()).hexdigest() for k in ('qpos','qvel','ctrl','pad_N','sole_metrics')}

def collect(name,compare=None):
    def get(s):return json.loads((OUT/(name+s+'.json')).read_text(encoding='utf8'))
    meta=get('');contact=get('_audit');raw=get('_raw');end=get('_outcome')
    qhash=hashes(name)
    same=bool(qhash==hashes(compare)) if compare else None
    if not (qhash['qpos']==contact['qpos_sha256']==raw['qpos_sha256']==end['qhash']==meta['qhash']):
        raise ValueError('Mixed trajectories. Rebuild derived files from the same raw data.')
    extra=dict(independent_contact_test=contact['passed'],raw_mesh_test=raw['passed'],
         completed_plateau_release=abs(end['coast_hands_work_J'])<1.e-8 and
             abs(end['coast_extra_work_J'])<1.e-8 and end['max_abs_grade_in_coast']<1.e-6 and
             end['stable_below_5mm_s_duration']>1. and end['coast_surface_work_J']<0.)
    if compare:extra['repeat_identical']=same
    r=contact['windows']['gravity_loaded'];final=contact['windows']['terminal']
    record=dict(name=name,hashes=qhash,repeat_of=compare,checks={**contact['checks'],**extra},
        physics_frames=contact['frames'],duration_s=contact['duration_s'],
        solver_tolerance=meta['hill']['ccd'],mass_kg=contact['sphere_mass'],
        grades=[contact['grade_initial_deg'],contact['grade_high_deg'],contact['grade_terminal_deg']],
        progress_m=contact['progress_m'],height_m=contact['height_gain_m'],rollback_mm=contact['max_roll_back_mm'],
        min_ball_N=contact['min_ground_N'],min_combined_feet_N=contact['min_sole_pair_N'],
        min_knee_rad=contact['min_knee_rad'],min_joint_rad=contact['min_joint_rad'],
        peak_torque_fraction=contact['maximum_torque_fraction'],max_normal_error_deg=contact['max_normal_error_deg'],
        min_hand_at_grade_ge5_N=r['min_palm_N'],broad_fraction_ge5=r['broad_palm_fraction'],
        handoffs_ge5=end['handoffs_gravity_loaded'],slip_hand_foot_ball_mm_s_ge5=[
            r['physical_palm_slip_mm_s'],r['physical_foot_slip_mm_s'],r['physical_ball_slip_mm_s']],
        ball_first_on_deck_s=contact['first_ball_on_deck_s'],
        feet_first_entirely_on_deck_s=contact['first_both_feet_fully_on_deck_s'],
        release_s=end['first_full_release_s'],ball_full_stop_threshold_s=end['first_stable_below_5mm_s'],
        ball_final_beyond_deck_m=contact['center_beyond_deck_m'],
        feet_terminal_deck_clearance_m=final['footprint_min_to_deck_m'],
        final_second_ball_speed_peak_mm_s=contact['terminal_max_sphere_speed_mm_s'],
        final_second_ball_displacement_mm=contact['terminal_sphere_drift_mm'],
        final_second_body_speed_peak_mm_s=contact['terminal_max_base_speed_mm_s'],
        terminal_individual_foot_min_N=contact['terminal_min_individual_foot_N'],
        coast_motion_m=end['center_progress_after_release_m'],coast_energy_J=end['first_rest_energy_J'],
        coast_floor_work_J=end['coast_surface_work_J'],terminal_torso_deg=end['final_torso_pitch_deg'],
        sphere_min_mm=raw['sphere_min_mm'],self_min_mm=raw['self_min_mm'],
        shoe_floor_interval_mm=[[v['lower_bound_mm'],v['witness_distance_mm']] for v in raw['shoe']])
    record['passed']=all(record['checks'].values())
    (OUT/(name+'_validated.json')).write_text(json.dumps(record,indent=2),encoding='utf8')
    print(name,'checks',record['passed'],[k for k,v in record['checks'].items() if not v],qhash['qpos'])
    if not record['passed']:raise RuntimeError('Validation failed. Keep the raw run for diagnosis.')
    return record

def validate(name,compare=None):
    contact=replay(name)
    raw=raw_audit(name)
    summarize(name)
    if contact['passed'] and raw['passed']:export(name)
    return collect(name,compare)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name',help='New local trace basename for a fresh run.')
    p.add_argument('--recipe',choices=['17a','17b','18a','18b','18e'],default='17b')
    p.add_argument('--compare')
    p.add_argument('--rolling',action='store_true',
                   help='Also verify rolling momentum and contrast isolated coasts with and without rolling resistance.')
    choice=p.add_mutually_exclusive_group()
    choice.add_argument('--validate-only',action='store_true')
    choice.add_argument('--collect-only',action='store_true')
    choice.add_argument('--trace-only',action='store_true')
    args=p.parse_args()
    if args.trace_only and args.rolling:p.error('--rolling requires verified output.')
    OUT.mkdir(exist_ok=True)
    if not (args.validate_only or args.collect_only):
        if (OUT/(args.name+'.npz')).exists():raise FileExistsError(args.name)
        generate(args.name,args.recipe)
    if not args.trace_only:(collect if args.collect_only else validate)(args.name,args.compare)
    if args.rolling:
        from roll_check import inspect_rolling
        if not inspect_rolling(args.name)['passed']:
            raise RuntimeError('Independent curved-surface rolling audit failed.')
