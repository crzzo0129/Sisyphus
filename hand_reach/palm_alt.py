"""A simpler matched strategy: raise the palms, keep the arm-only posture.

Only one end-reference parameter changes. The arm abduction, pelvis, trunk,
elbow costs, nominal speed, gait timing, foot trajectories and optimizer all
stay at the original hands-only values. No chest-load command is allowed.
The shoulder hard cap and planning reserve are identical to shoulder_caps.
"""
import shoulder_caps as C
import caps_metrics as M
import cap_replay as R
import numpy as np
import argparse,json,csv
from collections import Counter
from dataclasses import replace

ROOT=C.OUTCAP.parent/'palm_height'
LEVELS=(7,10,13)
HEIGHTS=(735,785,835,885)
MODES=('at_gate','prepared')
PREFIX='../caps/common25.npz'
def name(h,cap,schedule):
    return ROOT/('h%03d_%s_c%02d.json'%(h,schedule,cap))
def nominal(cap,schedule):
    return C.OUTCAP/(schedule+'_c%02d.json'%cap)
def read(file):
    return json.loads(file.read_text(encoding='utf8'))
def tail(path):
    return path.with_name(path.stem+'_hands.npz')

def run(h,cap,schedule):
    assert h in HEIGHTS and cap in (*LEVELS,25) and schedule in MODES
    ROOT.mkdir(exist_ok=True)
    file=name(h,cap,schedule)
    r,o,_,_,xml=C.robot(C.DEFAULTS[1])
    front,gate,bad0,state,why=C.load_prefix(C.OUTCAP/'common25.npz')
    assert not why and gate['trigger_s']==24.196
    seed=C.digest(state)
    p,c,plan,grade,config=C.parameters(C.DEFAULTS[0])
    assert p.hz==.735 and p.share==0. and p.trigger<0.
    assert C.world_xml(r.scene,o,p,r.surface)==xml
    dt=r.scene.dt
    start=len(front['t']);steps=round(p.duration/dt)
    onset=start if schedule=='at_gate' else C.EVENT_INDEX
    C.physical_cap(r.m,25)
    C.verify_state(r.m,r.d,state)
    p=replace(p,cycles=float(gate['cycle']),switch=gate['trigger_s'],hz=h/1000.)
    local=C.Local(r,o,p,c)
    back=C.allocate(steps-start);bad=bad0.copy()
    reason='complete';done=0
    for i in range(start,steps):
        if i==onset:
            C.physical_cap(r.m,cap);C.plan_cap(local.ctl,cap)
        try:failure=C.step(r,back,i-start,i,local,cap if i>=onset else 25,bad)
        except (RuntimeError,ValueError,np.linalg.LinAlgError) as exc:
            reason='QP '+repr(exc);break
        done=i-start+1
        if failure:reason=failure;break
    back=C.truncate(back,done)
    A=C.combine(front,back)
    np.savez_compressed(tail(file),**back)
    z=C.evaluate(A,gate,schedule,cap,'hands',reason,r.scene,bad,seed)
    z['max_chest_N']=float(A['N'][:,2].max())
    if z['max_chest_N']>1.e-5:
        z['strict']=z['task']=False
        z['failed_checks'].append('chest_contact')
    label='pass' if z['strict'] else 'quality' if z['task'] else 'fail'
    packet=dict(schedule=schedule,cap_Nm=cap,physical_scale=1.,qp_headroom=.06,
        shoulder_joint_ids=(1+C.IDX).tolist(),initial_model_sha256=C.hashlib.sha256(xml.encode('utf8')).hexdigest(),
        prefix=PREFIX,gate=gate,shared_state_sha256=seed,thresholds=C.LIMITS,
        source=list(C.DEFAULTS),branches={'hands':z},status=label,palm_height_mm=h,
        timeseries_stats=M.entire(A,onset*dt))
    ref=read(nominal(cap,schedule))
    assert ref['shared_state_sha256']==seed and ref['initial_model_sha256']==packet['initial_model_sha256']
    if h==735:
        with np.load(tail(nominal(cap,schedule))) as source:
            for k in C.FIELDS:
                if not np.array_equal(source[k],back[k]):raise AssertionError(('baseline changed',k))
        packet['baseline_bitwise_verified']=True
    file.write_text(json.dumps(packet,indent=2,allow_nan=False),encoding='utf8')
    print(file.stem,label,'time %.3f x %.3f shoulder %.2f chest %.2f '%(
        z['t_end'],z['x_m'],z['post_gate_peak_Nm'],z['max_chest_N']),z['failed_checks'],flush=True)

def baseline(h,cap,s):
    path=nominal(cap,s);orig=read(path);z=orig['branches']['hands']
    test=path.parent/'checks'/path.name
    audit=read(test) if test.is_file() else {}
    return z,audit,path

def summarize():
    ROOT.mkdir(exist_ok=True)
    rows=[]
    metrics={}
    schedules=[('at_gate',25)]+[(s,cap) for s in MODES for cap in LEVELS]
    grid=[];expected=0
    for s,cap in schedules:
        for h in HEIGHTS:
            expected+=1
            if h==735:
                z,audit,file=baseline(h,cap,s)
            else:
                file=name(h,cap,s)
                if not file.is_file():continue
                p=read(file);z=p['branches']['hands']
                test=ROOT/'checks'/file.name
                audit=read(test) if test.is_file() else {}
            with np.load(tail(file)) as data:
                B={k:data[k] for k in ('t','N','tau','qpos','qvel','qmargin','active_cap')}
            rms=M.one_window(B,28.52,34.6)
            approach=M.one_window(B,24.196,28.52)
            onset=28.52 if s=='prepared' else 24.196
            all_after=M.entire(B,onset)
            metrics[file.stem]=dict(cruise=rms,approach=approach,post_gate=all_after)
            gate=read(file)['gate']
            raw={'hz_mm':h,'schedule':s,'cap_Nm':cap,'time_s':z['t_end'],
                'status':'pass' if z['strict'] else 'quality' if z['task'] else 'fail',
                'audit':audit.get('ok'),'clip_frames':audit.get('branches',{}).get('hands',{}).get('raw_clipped_frames'),
                'failures':' '.join(z['failed_checks']),'cause':z['reason'],'x_m':z['x_m'],
                'gate_s':gate['trigger_s'],'state_sha256':z['branch_state_hash'],
                'y_m':z['max_y_m'],'rollback_mm':z['max_rollback_m']*1000.,'min_joint_rad':z['qmargin_rad'],
                'max_chest_N':float(B['N'][:,2].max()),'min_foot_N':z['min_foot_N'],'min_hand_N':z['min_contact_N'],
                'peak_upper_N':float(B['N'][:,:3].sum(axis=1).max()),'peak_shoulder_after_Nm':all_after['post_onset_peak_shoulder_Nm'],
                'cruise_speed_mps':rms['cruise_mps'] if rms else None,
                'cruise_elbow_peak_Nm':rms['groups']['elbow']['peak_Nm'] if rms else None,
                'cruise_shoulder_peak_Nm':rms['groups']['shoulder']['peak_Nm'] if rms else None,
                'cruise_shoulder_rms_Nm':rms['groups']['shoulder']['norm_rms_Nm'] if rms else None,
                'cruise_wristpy_peak_Nm':float(abs(B['tau'][(B['t']>=28.52)&(B['t']<34.6)][:,[20,21,27,28]]).max()) if rms else None,
                'cruise_positive_J_m':rms['groups']['all']['positive_J_m'] if rms else None}
            rows.append(raw)
            print(s,cap,h,raw['status'],raw['failures'],flush=True)
    data=dict(heights_mm=HEIGHTS,cap_Nm=[25,*LEVELS],rows=rows,metrics=metrics,
        expected=expected,complete=len(rows)==expected,all_audited=len(rows)==expected and all(r['audit'] for r in rows))
    (ROOT/'height_grid.json').write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')
    with (ROOT/'height_grid.csv').open('w',newline='',encoding='utf-8-sig') as f:
        tab=csv.DictWriter(f,fieldnames=rows[0].keys())
        tab.writeheader();tab.writerows(rows)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('op',choices=('sweep','audit','summary'))
    ap.add_argument('--heights',nargs='+',type=int,choices=HEIGHTS,default=HEIGHTS[1:])
    ap.add_argument('--caps',nargs='+',type=int,choices=(25,*LEVELS),default=(25,*LEVELS))
    ap.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    ap.add_argument('--skip-existing',action='store_true')
    args=ap.parse_args()
    if args.op=='sweep':
        for cap in args.caps:
            for mode in args.modes:
                if cap==25 and mode=='prepared':continue
                for h in args.heights:
                    if args.skip_existing and name(h,cap,mode).is_file():continue
                    run(h,cap,mode)
    elif args.op=='audit':
        R.OUTCAP=ROOT;R.audit('h*')
    else:summarize()
