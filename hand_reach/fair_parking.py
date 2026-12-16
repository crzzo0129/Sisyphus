"""Accelerate stop-controller screening by replaying the common approach.

This is only an experiment-selection tool. It requires a saved complete
pure-hand push using 'warn' (or 'clip' at zero delay). Rebuild the full
MuJoCo state by replaying that push to 42.72 s. Also replay the controller's
first-order lateral reference filter from the measured history. Validate the
unchanged-policy continuation before any alternative can be scored. Re-run
selected candidates from the load cue with fair_hold.py before comparison.
"""
import argparse,json
from pathlib import Path
import numpy as np
import fair_push as F
import fair_hold as H
from fair_summary import write_csv
import cap_replay as R
C=F.C
ART=F.ROOT/'parking'
CUT=42.72

class Screen:
    def __init__(self,ms,cap,source_tag=None,baseline=None,cut_s=CUT):
        self.w=w=F.World();r=w.r
        tag=source_tag or ('warn' if ms else 'clip')
        base_spec=baseline or H.Stop()
        self.cut_s=cut_s
        self.cap=cap;self.ms=ms
        self.origin=file=F.path(tag,ms,cap)
        meta=F.read(file)
        self.entry=meta['branches']['hands']
        assert self.entry['max_chest_N']<1.e-5
        if not source_tag:assert self.entry['complete']
        assert self.entry['t_end']>cut_s+.05
        with np.load(F.trace(file,'hands')) as source:
            self.A=a={k:source[k] for k in C.FIELDS}
        self.cut=cut=round((cut_s-F.GATE)/F.DT)
        self.steps=round((F.DURATION-F.GATE)/F.DT)
        self.before_plan=base_spec.voluntary
        self.pre=pre=C.truncate(a,cut)
        C.physical_cap(r.m,25)
        C.verify_state(r.m,r.d,w.state)
        self.start=start=len(w.front['t'])
        self.audit=R.trace_step(r.m,r.d,r.labels,pre,start,cap,start+ms//2)
        assert max(self.audit['errors'])<1.e-7
        assert np.array_equal(r.d.qpos,a['qpos'][cut])
        self.before=C.export(r.m,r.d)
        ctl,p,c=F.design(r,w.o,'hands',base_spec,w.gate,w.xml)
        assert ctl.ref.obs is ctl.d and c.capture
        for j,t in enumerate(pre['t']):
            ctl.d.qpos[1]=a['qpos'][j,1];ctl.d.qvel[1]=a['qvel'][j,1]
            ctl.ref.sample(t)
        self.err=ctl.ref.err
        self.base,check=self.try_one('baseline',base_spec)
        self.control_error={k:float(abs(check[k]-a[k][cut:]).max()) for k in C.FIELDS}
        print('Pre-stop replay',self.control_error,flush=True)
        if max(self.control_error.values())>1.e-7:raise AssertionError('Mismatched reconstruction')

    def try_one(self,tag,spec):
        w=self.w;r=w.r
        assert spec.begin>self.cut_s+.002
        C.physical_cap(r.m,self.cap)
        C.verify_state(r.m,r.d,self.before)
        local,p,c=F.design(r,w.o,'hands',spec,w.gate,w.xml)
        local.ref.err=self.err
        spec.prepare(local,'hands',self.cap,self.ms)
        C.physical_cap(r.m,self.cap)
        tail=C.allocate(self.steps-self.cut)
        why='complete';bad=w.bad.copy()
        planning=np.full(self.steps,self.before_plan)
        done=0
        for j in range(len(tail['t'])):
            i=self.start+self.cut+j
            limit=spec.planning_limit((self.cut+j)*F.DT,self.ms*.001,self.cap)
            planning[self.cut+j]=limit
            local.ctl.tmin[C.IDX]=-limit;local.ctl.tmax[C.IDX]=limit
            try:err=C.step(r,tail,j,i,local,self.cap,bad)
            except (RuntimeError,ValueError,np.linalg.LinAlgError) as exc:
                why='QP '+repr(exc);break
            done=j+1
            if err:why=err;break
        tail=C.truncate(tail,done)
        back=C.combine(self.pre,tail)
        obj=F.judge(r,w.front,back,bad,w.gate,'hands',why,self.cap,self.ms,planning[:len(back['t'])])
        keys=['status','strict','t_end','reason','sustained_height_mm','sustained_vx_mps','sustained_vy_mps',
              'sustained_range_x_mm','sustained_range_y_mm','min_foot_N','min_contact_N','max_rollback_m','max_y_m',
              'post_event_clip_pct','qmargin_rad','state_hash']
        row={k:obj[k] for k in keys}
        row.update(policy=tag,source=self.origin.stem,failures=' '.join(obj['failed_checks']))
        if why!='complete' or not obj['original_task'] and any(k not in ('hold','hold_3s','height_350','height_500') for k in obj['failed_checks']):
            row['score']=1.e6
        else:
            row['score']=max(row['sustained_vx_mps']/.010,row['sustained_vy_mps']/.020,
                row['sustained_range_x_mm']/20.,row['sustained_range_y_mm']/20.,row['max_rollback_m']/.020)
        print(tag,obj['status'],row['score'],row['failures'],flush=True)
        return row,tail

def sweep(ms,cap,policies,select=False,extended=False,damping=False):
    options=H.DAMP_GRID if damping else H.EXTRA_STOP if extended else H.OPTIONS
    policies=policies or list(options)
    ART.mkdir(exist_ok=True)
    tester=Screen(ms,cap)
    out=[tester.base]
    dest=ART/((('damping' if damping else 'finalbox' if extended else 'screen')+'_d%04d_c%02d')%(ms,cap))
    for tag in policies:
        z,_=tester.try_one(tag,options[tag]);out.append(z)
        body=dict(cut_s=CUT,prefix=tester.audit,baseline_errors=tester.control_error,
                  prior=tester.origin.stem,rows=out)
        F.dump(dest.with_suffix('.json'),body)
        write_csv(dest.with_suffix('.csv'),out)
    passed=[x for x in out[1:] if x['strict']]
    if select and passed:
        top=min(passed,key=lambda x:x['score'])
        tag=top['policy'];print('Re-running full matched controllers',tag,flush=True)
        p=F.World().run(tag,options[tag],ms,cap,F.MODES,True)
        assert p['branches']['hands']['state_hash']==top['state_hash']

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--lead',type=int,default=4324);ap.add_argument('--cap',type=int,default=7)
    ap.add_argument('--policies',nargs='+',choices=[*H.OPTIONS,*H.EXTRA_STOP,*H.DAMP_GRID])
    ap.add_argument('--final-box',action='store_true')
    ap.add_argument('--damping',action='store_true')
    ap.add_argument('--rerun-best',action='store_true')
    opt=ap.parse_args();sweep(opt.lead,opt.cap,opt.policies,opt.rerun_best,opt.final_box,opt.damping)
