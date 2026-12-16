"""Cross-check the two information conditions and all seven physical caps.

This summary repeats the criterion from shoulder_caps, never retunes it.
It additionally measures the clipping of the *raw* joint servo demand by
the plant and compares it with the independent trace replay. Entries with
a failed common approach are recorded as one outcome, not two observations.
"""
from pathlib import Path
import numpy as np, json, argparse, csv
import shoulder_caps as C
import caps_metrics as M

SUBDIRS={'aware':C.OUTCAP,'unaware':C.OUTCAP.parent/'caps_unaware'}
NAMES=('hands','hybrid')
EPS=1.e-7

def data(path):
    with np.load(path) as z:return {k:z[k] for k in C.FIELDS}
def initial_motion():
    nominal=SUBDIRS['aware']
    return {k:data(nominal/('at_gate_c25_'+k+'.npz')) for k in NAMES}
def metadata():
    m=C.mj.MjModel.from_xml_path(str(C.ROOT_OUT/(C.DEFAULTS[1]+'.xml')))
    assert np.array_equal(m.actuator_trnid[C.IDX,0],C.IDX+1)
    gain=m.actuator_gainprm[C.IDX,0]
    assert np.allclose(m.actuator_biasprm[C.IDX,:3],np.column_stack((np.zeros(6),-gain,np.zeros(6))))
    assert np.allclose(m.actuator_gear[C.IDX,0],1.)
    assert not m.actuator_forcelimited[C.IDX].any()
    return m,gain

def status(r):
    return 'pass' if r['strict'] else 'quality' if r['task'] else 'fail'

def saturation(A,n,cap,gain):
    u=A['ctrl'][:,C.IDX];q=A['qpos'][:,7+C.IDX]
    raw=(u-q)*gain
    actual=A['tau'][:,C.IDX]
    limits=A['active_cap'][:,None]
    err=float(np.max(abs(np.clip(raw,-limits,limits)-actual)))
    if err>=EPS:raise AssertionError(('Incorrect commanded or realized force',err))
    clipped=np.max(abs(raw-actual),axis=1)>EPS
    if n>0:assert not clipped[:n].any()
    count=int(clipped.sum())
    post=actual[n:];raw=raw[n:];t=A['t'][n:];N=A['N'][n:,:3]
    if len(t)==0:
        return dict(clip_count=count,raw_reconstruction_error=err,post_cap_s=0.)
    impulse=float(N.sum()*.002)
    ratio=np.max(abs(post),axis=1)/limits[n:,0]
    return dict(post_cap_s=.002*len(post),clip_count=count,clip_time_s=.002*count,
        clip_fraction_pct=100.*count/len(post),raw_reconstruction_error=err,
        raw_peak_Nm=float(abs(raw).max()),actual_peak_Nm=float(abs(post).max()),
        max_clipped_Nm=float(abs(raw-post).max()),
        at_93pct_of_physical_pct=float(100.*np.mean(ratio>=.93)),
        post_cap_norm_rms_Nm=float(np.sqrt(np.sum(post**2,axis=1).mean())),
        post_cap_shoulder_Nm2s=float((post**2).sum()*.002),
        post_cap_chest_pct=float(100.*N[:,2].sum()*.002/max(impulse,1.e-9)),
        post_cap_upper_min_N=float(N.sum(axis=1).min()),
        post_cap_first_chest_s=next((float(x) for x in t[N[:,2]>=10.]),None))

def collect(partial=False):
    plant,gain=metadata()
    ref=initial_motion()
    dt=plant.opt.timestep
    W=C.load_prefix(C.OUTCAP/'common25.npz')
    shared_state=C.digest(W[3])
    common=W[0]
    gate=len(common['t'])
    assert abs(gate*dt-24.196)<1.e-9
    final=C.EVENT_INDEX
    h=(C.OUTCAP/'at_gate_c25.json')
    model=M.read(h)['initial_model_sha256']
    summary=[];rows=[];c25={};witness=None;checks=0;bad=0
    for label,root in SUBDIRS.items():
        for schedule in C.SCHEDULES:
            for cap in C.CAPS:
                name=schedule+'_c%02d'%cap
                path=root/(name+'.json')
                if not path.is_file():
                    if not partial:raise FileNotFoundError(path)
                    continue
                p=M.read(path)
                assert p['thresholds']==C.LIMITS and p['initial_model_sha256']==model
                if label=='aware':assert p['qp_headroom']==.06
                else:assert not p.get('planner_aware_of_cap',True) and p['qp_absolute_bound_Nm']==23.5
                proofs=root/'checks'/path.name
                audit=M.read(proofs) if proofs.is_file() else {}
                if audit:
                    checks+=1;bad+=int(not audit['ok'])
                    assert audit['max_abs_error']<EPS and audit['max_overrun_Nm']<EPS
                    assert audit['branch_state']==p['shared_state_sha256']
                elif not partial:raise FileNotFoundError(proofs)
                head=common if p['prefix']=='common25.npz' else data(root/p['prefix'])
                assert np.array_equal(head['qpos'][0],common['qpos'][0])
                assert np.array_equal(head['qvel'][0],common['qvel'][0])
                paired=bool(p['gate'])
                if schedule!='full':
                    assert p['shared_state_sha256']==shared_state
                    assert p['gate']==W[1]
                if not paired:
                    assert schedule=='full'
                    assert p['branches']['hands']['state_hash']==p['branches']['hybrid']['state_hash']
                trigger=p['gate'].get('trigger_s')
                n=0 if schedule=='full' else gate if schedule=='at_gate' else final
                pair=dict(information=label,schedule=schedule,cap_Nm=cap,gate_s=trigger,
                    evaluated_onset_s=n*dt,branch_sha=p['shared_state_sha256'],paired=paired,audit=audit.get('ok'))
                for kind in NAMES if paired else ('hands',):
                    r=p['branches'][kind]
                    if paired:
                        tail=data(root/(name+'_'+kind+'.npz'))
                        if schedule!='full':
                            j=n-gate
                            assert all(np.array_equal(tail[k][:j],ref[kind][k][:j]) for k in C.FIELDS)
                            assert all(np.array_equal(tail[k][j],ref[kind][k][j]) for k in ('qpos','qvel'))
                        A=C.combine(head,tail)
                    else:A=head
                    assert abs(dt*len(A['t'])-r['t_end'])<1.e-8
                    assert np.all(A['active_cap'][:n]==25.) and np.all(A['active_cap'][n:]==cap)
                    assert C.digest(A['qpos'])==r['state_hash']
                    if cap==25:
                        expected=c25.setdefault(kind,r['state_hash'])
                        assert r['state_hash']==expected
                    if schedule=='at_gate':
                        state=C.digest(np.r_[A['qpos'][n],A['qvel'][n]])
                        if witness is None:witness=state
                        assert state==witness
                    sat=saturation(A,n,cap,gain)
                    if audit:
                        clipped=audit['prefix_replay']['raw_clipped_frames']+audit['branches'][kind]['raw_clipped_frames']
                        assert sat['clip_count']==clipped
                    foot=M.periods(A['t'],A['N'][:,3:5].sum(axis=1))
                    upper=M.periods(A['t'],A['N'][:,:3].sum(axis=1))
                    arm=status(r)
                    if not paired:
                        pair['hands']=pair['hybrid']='pre'
                    else:pair[kind]=arm
                    row=dict(information=label,schedule=schedule,cap_Nm=cap,mode=kind if paired else 'common',
                      status=arm if paired else 'pre',gate_s=trigger,evaluated_onset_s=n*dt,
                      t_end_s=r['t_end'],physical_stop=r['reason'],failed_checks=' '.join(r['failed_checks']),
                      x_m=r['x_m'],post_gate_x_m=r['post_gate_x_m'],y_m=r['max_y_m'],
                      rollback_mm=r['max_rollback_m']*1000.,hold_vx=r['end_vx_mps'],hold_vy=r['end_vy_mps'],
                      min_margin_rad=r['qmargin_rad'],max_other_N=r['peak_other_N'],
                      min_ground_N=r['min_ground_N'],min_feet_N=foot['min_N'],
                      low_feet_ms=foot['under_10_N_ms'],lost_feet_ms=foot['unloaded_ms'],
                      min_upper_N=upper['min_N'],low_upper_ms=upper['under_10_N_ms'],
                      lost_upper_ms=upper['unloaded_ms'],state_hash=r['state_hash'],
                      audit=audit.get('ok'),**sat)
                    rows.append(row)
                print('%7s %8s %2d %7s %7s'%(label,schedule,cap,pair['hands'],pair['hybrid']),flush=True)
                summary.append(pair)
    if not partial:assert checks==42 and not bad
    out=dict(mujoco=C.mj.__version__,model_sha=model,solver_state_sha=shared_state,
        branch_qpos_qvel_sha=witness,gate_s=gate*dt,delayed_onset_s=final*dt,dt_s=dt,
        planned_caps=C.CAPS,thresholds=C.LIMITS,physical_shoulder_joint_ids=(1+C.IDX).tolist(),
        shoulder_Kp=gain.tolist(),raw_formula='(ctrl-qpos)*Kp for the six uncoupled position servos.',
        checks=checks,expected=42,audits_ok=checks==42 and not bad,
        legend={'pre':'Shared failure before the two actions could diverge.',
            'pass':'Passed all constraints and all 2 ms contact checks.',
            'quality':'Finished and held, but a contact or support quality check failed.',
            'fail':'Failed a task, range, or contact-identity constraint.'},
        schedules={'full':'Hard cap from t=0. Common history can fail before branching.',
         'at_gate':'Hard cap active at the same detected state for every branch.',
         'prepared':'Pose choice from the same detected state. Derating 4.324 seconds later, then poses differ.'},
        information={'aware':'Planner bound = 0.94 times the active physical cap.',
         'unaware':'Planner bound = 23.5 Nm throughout, independent of the physical cap.'},
        pairs=summary,records=rows)
    tag='comparison_partial' if partial else 'comparison'
    (C.OUTCAP/(tag+'.json')).write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')
    with (C.OUTCAP/(tag+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        columns=list(dict.fromkeys(k for row in rows for k in row))
        tab=csv.DictWriter(f,fieldnames=columns)
        tab.writeheader();tab.writerows(rows)
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--partial',action='store_true')
    collect(ap.parse_args().partial)
