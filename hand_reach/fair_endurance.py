"""Stress test a longer uninterrupted stop from the same decision state.

This reruns the entire decision-to-end rollout. The 15 s hold starts exactly
where the standard 3 s hold starts. The physical model, gait, warning, actuators
and controller parameters are unchanged. The complete shared part of each pair
must compare byte-for-byte with the 47.8 s trial. The hold is a finite test,
not a stability guarantee. No external load or position constraint is added.
"""
import argparse
import numpy as np
import fair_push as F
from fair_runner import make
from fair_summary import write_csv

PRIMARY=F.ROOT
END=F.DURATION
START=END-F.HOLD
ROOT=PRIMARY.parent/'endurance'
HOLD=15.
LEAD=4324
BASIC=((7,'late_hold','hands'),(7,'late_hold','hybrid'),
       (7,'gentle_hi','hands'),(7,'lean','hybrid'),(6,'clip','hybrid'),(6,'lean','hybrid'))
def settings():
    F.ROOT=ROOT;F.HOLD=HOLD;F.DURATION=START+HOLD
def selections(extra):
    take=list(BASIC)
    for arg in extra:
        cap,tag,role=arg.split(':')
        assert role in F.MODES and tag.isascii() and tag.replace('_','').isalnum()
        if (int(cap),tag,role) not in take:take.append((int(cap),tag,role))
    return take
def analysis(file,mode,m):
    short=PRIMARY/file.name
    a,b=[F.read(p) for p in (short,file)]
    u,v=[obj['branches'][mode] for obj in (a,b)]
    assert u['strict'] and b['duration']==START+HOLD and b['hold_s']==HOLD
    for k in ('lead_ms','policy','cap_Nm','shared_state_sha256','parameters','initial_model_sha256','stop_cycle'):
        assert a[k]==b[k]
    check=F.read(ROOT/'checks'/file.name)
    assert check['ok'] and check['branch_state']==F.SHARED
    assert check['branches'][mode]['raw_clipped_frames']==v['post_event_clip_steps']
    count=round((END-F.GATE)/F.DT)
    with np.load(F.trace(file,mode)) as data:full={k:data[k] for k in data.files}
    with np.load(F.trace(short,mode)) as src:
        assert set(src.files)==set(full)
        for k in src.files:
            assert np.array_equal(src[k],full[k][:count]),(file,mode,k)
    sel=full['t']>=START-1.e-9
    q=full['qpos'][sel];vel=full['qvel'][sel];uact=full['tau'][sel]
    t=full['t'][sel];N=full['N'][sel]
    assert len(t)>=round((END-START)/F.DT)
    changes=q[:,36:38]-q[0,36:38]
    shoulder=uact[:,F.C.IDX]
    hard_request=(full['ctrl'][sel][:,F.C.IDX]-q[:,7+F.C.IDX])*m.actuator_gainprm[F.C.IDX,0]
    sat=np.max(abs(hard_request-shoulder),axis=1)>1.e-7
    r=np.ptp(changes,axis=0)
    xy_max=np.abs(vel[:,35:37]).max(axis=0)
    span=np.maximum.accumulate(changes,axis=0)-np.minimum.accumulate(changes,axis=0)
    fail=np.flatnonzero((np.abs(vel[:,35])>.010)|(np.abs(vel[:,36])>.020)|(span.max(axis=1)>.020))
    window=round(1./F.DT)
    rms=np.sqrt(np.mean(np.sum(shoulder**2,axis=1)))
    power=uact[:-1]*.5*(vel[:-1,6:35]+vel[1:,6:35])
    impulse=N[:,:3].sum()
    return dict(trial=file.stem,mode=mode,cap_Nm=b['cap_Nm'],policy=b['policy'],start_s=float(t[0]),
        expected_s=HOLD,held_interval_s=len(t)*F.DT,end_s=v['t_end'],pass_3s=u['strict'],
        pass_15s=v['strict'],cause=v['reason'],failure_checks=' '.join(v['failed_checks']).replace('hold_3s','hold_15s'),
        first_motion_violation_s=float(t[fail[0]]) if len(fail) else None,
        height_min_mm=v['sustained_height_mm'],max_vx_mmps=float(1000.*xy_max[0]),max_vy_mmps=float(1000.*xy_max[1]),
        final_vx_mmps=float(1000.*np.max(abs(vel[-window:,35]))),final_vy_mmps=float(1000.*np.max(abs(vel[-window:,36]))),
        range_x_mm=float(r[0]*1000.),range_y_mm=float(r[1]*1000.),net_x_mm=float(1000.*changes[-1,0]),
        net_y_mm=float(1000.*changes[-1,1]),min_upper_N=float(N[:,:3].sum(axis=1).min()),
        min_feet_N=float(N[:,3:5].sum(axis=1).min()),max_chest_N=float(N[:,2].max()),
        chest_share_pct=float(N[:,2].sum()/impulse*100.),shoulder_hard_clips_pct=float(sat.mean()*100.),
        positive_W=float(np.maximum(0.,power).sum(axis=1).mean()),shoulder_norm_rms_Nm=float(rms),
        body_norm_rms_Nm=float(np.sqrt(np.mean(np.sum(uact**2,axis=1)))),
        same_until_s=END,identical_fields=len(full),prefix_frames=count,trajectory=v['state_hash'],
        max_error=check['max_abs_error'],model_sha=b['initial_model_sha256'],branch_sha=b['shared_state_sha256'])

def run(opts):
    settings()
    cases=selections(opts.extra)
    w=F.World()
    if not opts.report_only:
        for cap,tag,mode in cases:
            name=F.rid(tag,LEAD,cap)
            p=F.read(PRIMARY/(name+'.json'))
            assert p['branches'][mode]['strict'] and p['duration']==END
            w.run(tag,make(p['parameters']),LEAD,cap,(mode,),opts.skip_existing)
        F.audit('*',opts.skip_existing)
    results=[]
    for cap,tag,mode in cases:
        r=analysis(F.path(tag,LEAD,cap),mode,w.r.m)
        results.append(r)
        print(r['trial'],mode,r['pass_15s'],r['range_x_mm'],r['range_y_mm'],r['max_vx_mmps'],r['max_vy_mmps'],flush=True)
    F.dump(ROOT/'extended.json',dict(results=results,stop_start_s=START,seconds=HOLD,
        note='Additional finite hold. Same state and full control from load gate. No release, external support or reset.'))
    write_csv(ROOT/'extended.csv',results)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--extra',nargs='*',default=[],help='Optional cap:policy:mode already passed in outputs/fair')
    ap.add_argument('--skip-existing',action='store_true');ap.add_argument('--report-only',action='store_true')
    run(ap.parse_args())
