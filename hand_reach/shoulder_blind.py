"""Control experiment. Keep the QP shoulder bound fixed at +/-23.5 Nm.

All timings, caps, integration, and checks are shared with shoulder_caps.
This process changes only the controller's knowledge of the hard motor
limit, and writes to a separate directory. The closed loop still receives
realized robot/stone states and real contacts every integration step.
"""
import shoulder_caps as core
import json,argparse
from pathlib import Path

DEST=core.OUTCAP.parent/'caps_unaware'
BASE=core.OUTCAP
NOMINAL=25.
ASSIGN=core.plan_cap

def unaware(ctl,physical_limit):
    # The nominal planner must have a private copy of every constraint.
    ASSIGN(ctl,NOMINAL)
    assert core.np.allclose(ctl.tmin[core.IDX],-23.5)
    assert core.np.allclose(ctl.tmax[core.IDX],23.5)

def install():
    DEST.mkdir(exist_ok=True)
    core.OUTCAP=DEST
    core.plan_cap=unaware
    # Copy the nominal, independently integrated, complete solver state.
    prefix=BASE/'common25.npz'
    if not (DEST/prefix.name).is_file():
        if prefix.is_file():(DEST/prefix.name).write_bytes(prefix.read_bytes())
        else:core.make_seed()
    if prefix.is_file():
        assert core.digest(core.load_prefix(prefix)[3])==core.digest(core.load_prefix(DEST/prefix.name)[3])

def annotate(task,cap,packet):
    packet['planner_aware_of_cap']=False
    packet['qp_headroom']=None
    packet['qp_assumed_cap_Nm']=NOMINAL
    packet['qp_absolute_bound_Nm']=.94*NOMINAL
    packet['nominal_qp_headroom']=.06
    for key,value in packet['branches'].items():
        if cap==25:
            other=BASE/(task+'_c25.json')
            if other.is_file():
                ref=json.loads(other.read_text(encoding='utf8'))['branches'][key]
                assert value['state_hash']==ref['state_hash']
    (DEST/(task+'_c%02d.json'%cap)).write_text(json.dumps(packet,indent=2,allow_nan=False),encoding='utf8')

def audit():
    import cap_replay
    cap_replay.OUTCAP=DEST
    cap_replay.audit('*')

def report():
    import shoulder_report,caps_metrics
    shoulder_report.OUTCAP=DEST
    caps_metrics.OUTCAP=DEST
    obj=shoulder_report.summarize()
    if obj is None:return
    obj['qp_reserve_pct']=None
    obj['qp_assumed_cap_Nm']=25.
    obj['qp_absolute_bound_Nm']=23.5
    obj['nominal_qp_reserve_pct']=6.
    obj['planner_aware_of_cap']=False
    (DEST/'summary.json').write_text(json.dumps(obj,indent=2),encoding='utf8')
    caps_metrics.run()

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('schedule',choices=list(core.SCHEDULES)+['all','audit','report'])
    ap.add_argument('caps',type=int,nargs='*')
    ap.add_argument('--retain',action='store_true')
    ap.add_argument('--skip-existing',action='store_true')
    a=ap.parse_args()
    install()
    if a.schedule=='audit':audit()
    elif a.schedule=='report':report()
    else:
        for task in core.SCHEDULES if a.schedule=='all' else [a.schedule]:
            for cap in a.caps or core.CAPS:
                path=DEST/(task+'_c%02d.json'%cap)
                if a.skip_existing and path.is_file():
                    old=json.loads(path.read_text(encoding='utf8'))
                    if old.get('planner_aware_of_cap') is False:continue
                q=core.run_cap(task,cap,a.retain)
                annotate(task,cap,q)
