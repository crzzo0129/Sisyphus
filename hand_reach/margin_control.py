"""Sensitivity check: remove the extra 6% headroom only after derating.

The physically imposed cap, shoulder axes, controllers, common load gate,
task criteria and clocks are unchanged. Before derating the normal 23.5 Nm
QP shoulder bound is preserved. This is a secondary diagnostic for the
three levels selected from the first seven-level experiment.
"""
import argparse,json,csv
import shoulder_caps as C
import cap_replay as R
import numpy as np

BASE=C.OUTCAP
DEST=BASE.parent/'margin100'
CAPS=(7,10,13)
SCHEDULES=('at_gate','prepared')
NOMINAL=C.plan_cap
def bound(ctl,cap):
    if cap==25.:NOMINAL(ctl,cap)
    else:
        ctl.tmin[C.IDX]=-float(cap)
        ctl.tmax[C.IDX]=float(cap)

def setup():
    DEST.mkdir(exist_ok=True)
    seed=DEST/'common25.npz'
    if not seed.is_file():seed.write_bytes((BASE/'common25.npz').read_bytes())
    C.OUTCAP=DEST;C.plan_cap=bound
    R.OUTCAP=DEST

def sweep(skip):
    for s in SCHEDULES:
        for cap in CAPS:
            path=DEST/(s+'_c%02d.json'%cap)
            if skip and path.is_file() and read(path).get('qp_headroom')==0.:continue
            r=C.run_cap(s,cap,True)
            r['qp_headroom']=0.
            r['before_qp_Nm']=23.5
            r['after_qp_Nm']=float(cap)
            path.write_text(json.dumps(r,indent=2,allow_nan=False),encoding='utf8')

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def summary():
    evidence=[]
    cases={'aware_94':BASE,'aware_100':DEST,'unaware':BASE.parent/'caps_unaware'}
    seed=C.digest(C.load_prefix(BASE/'common25.npz')[3])
    for s in SCHEDULES:
        for cap in CAPS:
            for label,loc in cases.items():
                file=loc/(s+'_c%02d.json'%cap)
                raw=read(file)
                assert raw['shared_state_sha256']==seed
                audit=read(loc/'checks'/file.name)
                assert audit['ok']
                for mode,r in raw['branches'].items():
                    check=audit['branches'][mode]
                    j=dict(schedule=s,cap_Nm=cap,policy=label,mode=mode,
                        status='pass' if r['strict'] else 'quality' if r['task'] else 'fail',
                        failed_checks=' '.join(r['failed_checks']),
                        t_end_s=r['t_end'],post_gate_m=r['post_gate_x_m'],peak_rollback_mm=1000.*r['max_rollback_m'],
                        min_upper_N=r['min_contact_N'],min_foot_N=r['min_foot_N'],qmin_rad=r['qmargin_rad'],
                        vy_tail_mps=r['end_vy_mps'],peak_after_gate_Nm=r['post_gate_peak_Nm'],
                        clipped_frames=check['raw_clipped_frames'])
                    evidence.append(j)
                    print(s,cap,label,mode,j['status'],flush=True)
    body=dict(cap_Nm=CAPS,schedules=SCHEDULES,branch_sha256=seed,rows=evidence)
    (DEST/'policy_margin.json').write_text(json.dumps(body,indent=2,allow_nan=False),encoding='utf8')
    with (DEST/'policy_margin.csv').open('w',encoding='utf-8-sig',newline='') as f:
        tab=csv.DictWriter(f,fieldnames=evidence[0].keys())
        tab.writeheader();tab.writerows(evidence)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('op',choices=('sweep','audit','summary'))
    ap.add_argument('--skip-existing',action='store_true')
    a=ap.parse_args();setup()
    if a.op=='sweep':sweep(a.skip_existing)
    elif a.op=='audit':R.audit('*')
    else:summary()
