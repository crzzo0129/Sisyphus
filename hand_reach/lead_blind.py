"""The same dose-by-timing experiment with unrevised QP torque bounds.

Use the exact lead_grid trial, verification and aggregation functions.
Only the controller's assumed absolute shoulder limit and output paths
are changed in this dedicated process. The physical hard caps are intact.
"""
import argparse,json
import lead_grid as L
import shoulder_blind as B

def install():
    B.install()
    assert B.core is L.core
    L.BASE=B.DEST
    L.ROOT=B.DEST.parent/'lead_unaware'
    same=L.core.run_cap
    def run(schedule,level,keep):
        p=same(schedule,level,keep)
        p['planner_aware_of_cap']=False
        p['qp_headroom']=None
        p['qp_assumed_cap_Nm']=25.
        p['qp_absolute_bound_Nm']=23.5
        p['nominal_qp_headroom']=.06
        return p
    L.core.run_cap=run

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('op',choices=('sweep','audit','summary'))
    ap.add_argument('--ms',nargs='+',type=int,default=L.GRID)
    ap.add_argument('--caps',nargs='+',type=int,default=L.LEVELS)
    ap.add_argument('--skip-existing',action='store_true')
    o=ap.parse_args()
    install()
    if o.op=='summary':
        z=L.summarize()
        z['planner_aware_of_cap']=False
        z['nominal_qp_bound_Nm']=23.5
        (L.ROOT/'lead_grid.json').write_text(json.dumps(z,indent=2,allow_nan=False),encoding='utf8')
    else:(L.audit if o.op=='audit' else L.sweep)(o.ms,o.caps,o.skip_existing)
