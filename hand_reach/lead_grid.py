"""Half-stride sampling of time available to prepare for a shoulder limit.

The baseline decision is always the same measured state at t=24.196 s.
The experimental factor is the delay *from* this decision *to* imposition
of the hard cap. Previously screened 7,10 and 13 Nm span the late crossover.
They are not new independent trial replications. Twelve additional times
at a fixed 0.38 s spacing probe the full approach and early loaded chest.
"""
import argparse, json, csv
from pathlib import Path
import numpy as np
import shoulder_caps as core

ROOT=core.OUTCAP.parent/'lead'
BASE=core.OUTCAP
LEVELS=(7,10,13)
GRID=tuple(range(380,4561,380))
EXTRA=4324
GATE_MS=24196
SHOULDERS=core.IDX

def location(ms):
    return BASE if ms in (0,EXTRA) else ROOT/('lead_%04d'%ms)
def key(ms):
    return 'at_gate' if ms==0 else 'prepared'
def filename(ms,cap):
    return location(ms)/(key(ms)+'_c%02d.json'%cap)
def readers(ms):
    return lambda cap:json.loads(filename(ms,cap).read_text(encoding='utf8'))

def sweep(leads,caps,skip):
    assert set(leads)<=set(GRID) and set(caps)<=set(LEVELS)
    source=BASE/'common25.npz'
    if not source.is_file():core.make_seed()
    for ms in leads:
        path=location(ms)
        path.mkdir(exist_ok=True,parents=True)
        seed=path/'common25.npz'
        if not seed.is_file():seed.write_bytes(source.read_bytes())
        core.OUTCAP=path
        core.EVENT_INDEX=(GATE_MS+ms)//2
        for cap in caps:
            file=filename(ms,cap)
            if skip and file.is_file() and readers(ms)(cap).get('lead_ms')==ms:continue
            print('LEAD',ms,'CAP',cap,flush=True)
            rec=core.run_cap('prepared',cap,True)
            assert abs(rec['gate']['trigger_s']*1000.-GATE_MS)<1.e-7
            rec['lead_ms']=ms
            rec['hard_cap_time_ms']=GATE_MS+ms
            for entry in rec['branches'].values():
                if entry['onset_s'] is not None:
                    assert abs(entry['onset_s']*1000.-GATE_MS-ms)<1.e-7
            file.write_text(json.dumps(rec,indent=2,allow_nan=False),encoding='utf8')

def audit(leads,caps,skip):
    import cap_replay as C
    m=C.mj.MjModel.from_xml_path(str(C.ROOT_OUT/(C.DEFAULTS[1]+'.xml')))
    gm=json.loads((C.ROOT_OUT/(C.DEFAULTS[1]+'.json')).read_text(encoding='utf8'))
    labels=C.terrain.contact_labels(m,C.terrain.Surface(C.terrain.Grade(**gm['grade'])))
    reference=core.digest(core.load_prefix(BASE/'common25.npz')[3])
    cache={}
    for ms in leads:
        path=location(ms)
        if not path.is_dir():continue
        if reference!=core.digest(core.load_prefix(path/'common25.npz')[3]):raise RuntimeError('Changed seed')
        C.OUTCAP=path
        C.EVENT_INDEX=(GATE_MS+ms)//2
        for cap in caps:
            file=filename(ms,cap)
            if not file.is_file():continue
            dest=path/'checks'/file.name
            if skip and dest.is_file():
                rec=json.loads(dest.read_text(encoding='utf8'))
                if rec.get('ok') and rec.get('lead_ms')==ms:continue
            rec=C.check(file,cache,m,labels)
            rec.update(lead_ms=ms,cap_time_ms=GATE_MS+ms)
            dest.write_text(json.dumps(rec,indent=2,allow_nan=False),encoding='utf8')

def branchfile(ms,cap,kind):
    path=filename(ms,cap)
    return path.with_name(path.stem+'_'+kind+'.npz')

def sample(A):
    keys=('t','qpos','qvel','tau','ctrl','N')
    with np.load(A) as z:return {k:z[k] for k in keys}

def summarize():
    rows=[];grid=[]
    expected=(len(GRID)+2)*len(LEVELS)
    reference={k:sample(branchfile(0,25,k)) for k in ('hands','hybrid')}
    origin=readers(0)(25)
    for ms in sorted((0,EXTRA,*GRID)):
        for cap in LEVELS:
            file=filename(ms,cap)
            if not file.is_file():continue
            p=readers(ms)(cap)
            assert origin['shared_state_sha256']==p['shared_state_sha256']
            assert origin['initial_model_sha256']==p['initial_model_sha256']
            auditfile=file.parent/'checks'/file.name
            audit_report=json.loads(auditfile.read_text(encoding='utf8')) if auditfile.is_file() else {}
            j=ms//2
            pair=dict(lead_ms=ms,cap_Nm=cap,audit_pass=audit_report.get('ok'),
                  from_screen=ms in (0,EXTRA))
            stamps=[]
            for mode,b in p['branches'].items():
                A=sample(branchfile(ms,cap,mode))
                z=reference[mode]
                assert all(np.array_equal(A[k][:j],z[k][:j]) for k in z)
                assert all(np.array_equal(A[k][j],z[k][j]) for k in ('qpos','qvel'))
                stamps.append(A['qpos'][j])
                state=core.digest(np.r_[A['qpos'][j],A['qvel'][j]])
                status='pass' if b['strict'] else 'quality' if b['task'] else 'fail'
                pair[mode]=status
                win=slice(max(0,j-50),j)
                N=A['N'];pre=N[win,:3]
                post=abs(A['tau'][j:,SHOULDERS])
                ix=np.flatnonzero(N[:,2]>=10.)
                entry=dict(lead_ms=ms,cap_Nm=cap,mode=mode,state_phase_sha=state,status=status,
                    audit=audit_report.get('ok'),t_end_s=b['t_end'],cause=b['reason'],
                    x_m=b['x_m'],max_y_m=b['max_y_m'],rollback_mm=b['max_rollback_m']*1000.,
                    min_joint_margin_rad=b['qmargin_rad'],min_support_N=b['min_foot_N'],
                    min_upper_N=b['min_contact_N'],min_ground_N=b['min_ground_N'],
                    min_chest_pre100ms_N=float(pre[:,2].min()) if j else None,
                    mean_chest_pre100ms_N=float(pre[:,2].mean()) if j else None,
                    chest_fraction_pre100ms=float(pre[:,2].sum()/max(pre.sum(),1.e-9)) if j else None,
                    first_chest_s=float(A['t'][ix[0]]) if len(ix) else None,
                    peak_shoulder_pre100ms_Nm=float(abs(A['tau'][win,SHOULDERS]).max()) if j else None,
                    peak_shoulder_after_Nm=float(post.max()),
                    hard_clip_frames=audit_report.get('branches',{}).get(mode,{}).get('raw_clipped_frames'),
                    failed_checks=' '.join(b['failed_checks']))
                rows.append(entry)
            pair['pelvis_delta_at_cap_m']=float(np.linalg.norm(stamps[0][:3]-stamps[1][:3]))
            pair['stone_delta_at_cap_m']=float(np.linalg.norm(stamps[0][36:39]-stamps[1][36:39]))
            assert ms>0 or np.array_equal(*stamps)
            grid.append(pair)
            print('%4d ms, %2d Nm, %7s %7s'%(ms,cap,pair['hands'],pair['hybrid']),flush=True)
    obj=dict(origin_sha256=origin['shared_state_sha256'],model_sha256=origin['initial_model_sha256'],
        gate=origin['gate'],grid_cap_Nm=list(LEVELS),planned_ms=list(GRID),screen_ms=[0,EXTRA],
        sampled=len(grid),expected=expected,all_audited=len(grid)==expected and all(g['audit_pass'] for g in grid),
        outcomes=grid,records=rows)
    ROOT.mkdir(exist_ok=True)
    (ROOT/'lead_grid.json').write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')
    if rows:
        with (ROOT/'lead_grid.csv').open('w',newline='',encoding='utf-8-sig') as f:
            tab=csv.DictWriter(f,fieldnames=rows[0].keys())
            tab.writeheader();tab.writerows(rows)
    return obj

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('op',choices=('sweep','audit','summary'))
    ap.add_argument('--ms',nargs='+',type=int,default=GRID)
    ap.add_argument('--caps',nargs='+',type=int,default=LEVELS)
    ap.add_argument('--skip-existing',action='store_true')
    opt=ap.parse_args()
    if opt.op=='summary':summarize()
    else:(audit if opt.op=='audit' else sweep)(opt.ms,opt.caps,opt.skip_existing)
