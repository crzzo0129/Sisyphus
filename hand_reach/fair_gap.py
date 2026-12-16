"""Hold the chest posture and hand targets fixed while varying physical reach.

Each paired reference is taken from fair_push.py or fair_custom.py. The
challenger has identical reference torso, pelvis, feet, palm targets, timing,
force limits and feedback. Only the desired forward clearance and commanded
chest share/activation differ. The real chest geometry is still enabled.
Any positive chest load above 1e-5 N disqualifies the pure-hand test.
"""
from dataclasses import dataclass,asdict,replace
from pathlib import Path
import argparse
import numpy as np
import fair_push as F
from fair_custom import Advanced,EXTRA
from fair_summary import write_csv

SOURCE=F.ROOT
DEST=SOURCE.parent/'gap'
SEPS=(15,35,60,90,120,150,180)
BASES=('standard','lean')
LEAD=4324

@dataclass(frozen=True)
class Match(Advanced):
    separation_mm:int=60
    source:str='standard'
    def reshape(self,mode,p,c):
        q,r,_,_,_=F.C.parameters(F.C.DEFAULTS[1])
        p=replace(p,ang=q.ang+self.pitch,waist=q.waist,pz=q.pz+self.pelvis_mm*.001,
            px=q.px,hy=q.hy+self.width_mm*.001,hz=q.hz+self.lift_mm*.001,
            gweight=q.gweight,cguard=q.cguard)
        c=replace(c,wg0=r.wg0)
        if mode=='hands':p=replace(p,gap=self.separation_mm*.001,share=0.,trigger=-.2)
        return p,c

def label(base,h):return 'm%s_h%03d'%(base,h)
def reference(base,cap):return SOURCE/(F.rid(base,LEAD,cap)+'.json')
def prepare(w,base,h,cap):
    old=F.read(reference(base,cap))
    spec=Match(**old['parameters'],separation_mm=h,source=base)
    ct=old['branches']['hybrid']
    assert old['shared_state_sha256']==F.SHARED and old['initial_model_sha256']==w.model_hash
    for mode in F.MODES:
        _,p,c=F.design(w.r,w.o,mode,spec,w.gate,w.xml)
        pose=asdict(p)
        if mode=='hands':
            assert pose['gap']==h*.001 and pose['share']==0 and pose['trigger']<0.
            for field in ('gap','share','trigger'):pose[field]=ct['reference'][field]
        assert pose==ct['reference']
        assert asdict(c)==ct['rule']
    return spec

def run(bases,caps,seps,skip):
    F.ROOT=DEST
    w=F.World()
    for cap in caps:
        for base in bases:
            if not reference(base,cap).is_file():raise FileNotFoundError(reference(base,cap))
            for h in seps:
                spec=prepare(w,base,h,cap)
                w.run(label(base,h),spec,LEAD,cap,('hands',),skip)

def collect(partial=False):
    F.ROOT=DEST
    w=F.World()
    rows=[]
    for file in sorted(DEST.glob('m*_d????_c??.json')):
        p=F.read(file)
        spec=p['parameters'];cap=p['cap_Nm'];base=spec['source'];h=spec['separation_mm']
        assert asdict(prepare(w,base,h,cap))==spec
        ref=reference(base,cap)
        cp=F.read(ref)
        assert cp['initial_model_sha256']==p['initial_model_sha256'] and cp['shared_state_sha256']==p['shared_state_sha256']
        for item,mode in ((file,'hands'),(ref,'hybrid')):
            audit=item.parent/'checks'/item.name
            if not partial:assert F.read(audit)['ok']
            data=F.read(item)
            b=data['branches'][mode]
            r=dict(trial=file.stem,template=base,cap_Nm=cap,lead_ms=LEAD,mode=mode,
                target_gap_mm=h if mode=='hands' else -.3,
                reference_trial=item.stem,shared_state=data['shared_state_sha256'],
                checksum=b['state_hash'],status=b['status'],reason=b['reason'],fails=' '.join(b['failed_checks']),
                clean35=b['heights']['350']['arrival_clean'],clean50=b['heights']['500']['arrival_clean'],
                duration_s=b['t_end'],success=b['strict'],chest_peak_N=b['max_chest_N'],
                chest_cruise_pct=b['late_cruise_chest_pct'],min_upper_N=b['min_contact_N'],
                min_foot_N=b['min_foot_N'],max_lateral_mm=b['max_y_m']*1000.,
                first_low_upper_s=b['first_gap_s'],total_low_upper_ms=b['below10_ms'],
                longest_low_upper_ms=b['max_gap_ms'],peak_shoulder_Nm=b['peak_shoulder_Nm'],
                rollback_mm=b['max_rollback_m']*1000.,peak_height_mm=b['peak_height_mm'],
                min_joint_rad=b['qmargin_rad'],peak_after_Nm=b['post_event_peak_Nm'],
                other_N=b['peak_other_N'],tail_vx_mps=b['sustained_vx_mps'],tail_vy_mps=b['sustained_vy_mps'])
            for key in ('350','500'):
                e=b['heights'][key]['energy']
                r['J_'+key]=e['groups']['all']['positive_J'] if e else None
                r['shoulder_sq_'+key]=e['groups']['shoulder']['norm_sq_Nm2s'] if e else None
                r['seconds_'+key]=e['seconds'] if e else None
            rows.append(r)
        print(file.stem,rows[-2]['status'],rows[-2]['fails'],'reference',rows[-1]['status'],flush=True)
    name='matched_partial' if partial else 'matched'
    F.dump(DEST/(name+'.json'),dict(rows=rows,
        invariant='With the same posture and hand reference, change only nominal chest clearance, activation and share.',
        repeated='Identical reference_trial rows reuse the same chest trial and do not constitute new measurements.'))
    write_csv(DEST/(name+'.csv'),rows)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('op',choices=('run','audit','summary'))
    ap.add_argument('--bases',nargs='+',choices=BASES,default=['standard'])
    ap.add_argument('--caps',nargs='+',type=int,default=[7])
    ap.add_argument('--gaps',nargs='+',type=int,default=SEPS)
    ap.add_argument('--skip-existing',action='store_true')
    ap.add_argument('--partial',action='store_true')
    a=ap.parse_args()
    if a.op=='run':run(a.bases,a.caps,a.gaps,a.skip_existing)
    elif a.op=='audit':F.ROOT=DEST;F.audit('*',a.skip_existing)
    else:collect(a.partial)
