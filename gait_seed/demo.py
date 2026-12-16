"""One-shot reproduction of the fixed-gravity 12-to-15-degree pushing demo."""
import os
for env in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[env]='1'

import argparse,json
from ramp import Runner,RampPlan,Grade,OUT
from ramp_review import model_for,replay
from seam_check import check as check_seams
from clearance import check as check_clearance
from audit import audit
from windows import summarize
from traction import traction
from ramp_export import export


def recipe():
    return RampPlan(tile9=True,arm_ratio=.94,guard_ankle=24.,final_follow=.85,
                    final_lateral_weight=3.3,mu_diag=.58,yaw_mix=12.,final_yaw_mix=10.),Grade(kind='planes',chords=16)


def verify(tag):
    m,cfg,surface,meta=model_for(tag)
    normal=check_seams(tag)
    metrics=audit(tag,cfg,model=m,surface=surface)
    phase=summarize(tag)
    gap=check_clearance(tag,stride=1,scene=cfg,model=m)
    report=replay(tag,m,write_xml=True,full=True)
    loads=traction(tag)
    export(tag)
    assert normal['inconsistent_loaded_contacts']==0
    assert report['qpos_max_error']<1.e-8 and report['qvel_max_error']<1.e-7
    assert report['visited_by_feet']==report['visited_by_ball']==report['full_geometry_segments']
    assert report['applied_force_peak']==0. and report['min_ball_ground_N']>0.
    assert report['center_arc_m']>=6. and metrics['max_abs_y_m']<.1
    assert metrics['min_joint_limit_margin_rad']>0. and metrics['other_normal_peak_N']==0.
    assert metrics['final_halfsec_speed_max_mps']<.01 and metrics['peak_rollback_m']<.02
    assert loads['total_foot_load_under_10N_frames']==0 and loads['min_stronger_palm_N']>=10.
    assert all(not v or v['distance_m']>.0 for v in gap['closest'].values())
    print('VERIFIED',tag,round(report['center_arc_m'],5),'m',
          round(phase['steady']['wide_force_fraction']*100.,2),'percent broad multi-point support')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag',help='A new local output basename, or an existing demo trace with --replay-only.')
    p.add_argument('--replay-only',action='store_true')
    p.add_argument('--trace-only',action='store_true')
    p.add_argument('--compare',help='Compare position hashes with this earlier local trace.')
    a=p.parse_args()
    if not a.replay_only:
        if (OUT/f'{a.tag}.npz').exists():raise FileExistsError('Choose an unused tag to preserve the old trace.')
        runner=Runner(*recipe())
        trace=runner.run()
        runner.save(a.tag,trace)
    if not a.trace_only:verify(a.tag)
    if a.compare:
        get=lambda t:json.loads((OUT/f'{t}.json').read_text(encoding='utf8'))['qhash']
        if get(a.tag)!=get(a.compare):
            raise RuntimeError('Position hashes differ. Compare physical metrics and software versions.')
        print('REPEAT MATCH',get(a.tag))
