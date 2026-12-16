"""Independent ledger checks for double-scored upper-slope results.

Use after 'fair_push.py audit'. Verifies the branch state and source arrays,
true actuator clipping, any distinct voluntary pre-clipping, the held-height
criterion and agreement with the earlier shorter horizon wherever applicable.
"""
import argparse
import numpy as np
import fair_push as F
import fair_custom as A
from fair_hold import Stop,FinalBox
from fair_carry import Ceiling,Retain
C=F.C

def verify(file,mode,world,reftrace):
    meta=F.read(file);z=meta['branches'][mode]
    assert meta['shared_state_sha256']==F.SHARED
    assert meta['initial_model_sha256']==world.model_hash
    assert F.path(meta['policy'],meta['lead_ms'],meta['cap_Nm'])==file
    audit=F.read(F.ROOT/'checks'/file.name)
    assert audit['ok'] and audit['branches'][mode]['raw_clipped_frames']==z['post_event_clip_steps']
    cap=meta['cap_Nm'];lead=meta['lead_ms'];onset=lead//2
    typ=Ceiling if 'virtual_Nm' in meta['parameters'] else FinalBox if 'hold_box_Nm' in meta['parameters'] else Stop if 'mix_force' in meta['parameters'] else A.Advanced if 'prep_s' in meta['parameters'] else F.Policy
    if typ==Ceiling and 'hold_box_Nm' in meta['parameters']:typ=Retain
    spec=typ(**meta['parameters'])
    with np.load(F.trace(file,mode)) as data:a={k:data[k] for k in data.files}
    t=a['t'];q=a['qpos'];n=len(t);ms=np.arange(n)*2
    assert np.array_equal(t,(len(world.front['t'])+np.arange(n))*F.DT)
    assert C.digest(np.concatenate([world.front['qpos'],q]))==z['state_hash']
    expected=np.where(ms>=lead,cap,25)
    assert np.array_equal(a['active_cap'],expected)
    plans=np.array([spec.planning_limit(i*.001,lead*.001,cap) for i in ms])
    assert abs(plans-a['planned']).max()<1.e-9
    gain=world.r.m.actuator_gainprm[C.IDX,0]
    input_tau=(a['ctrl'][:,C.IDX]-q[:,7+C.IDX])*gain
    hard_tau=np.clip(input_tau,-expected[:,None],expected[:,None])
    hard_error=float(abs(hard_tau-a['tau'][:,C.IDX]).max())
    assert hard_error<1.e-8
    software_error=0.;pre_count=0
    if 'requested' in a:
        wanted=a['requested'];bound=a['voluntary_cap']
        assert not a['pre_clipped'][onset:].any() and (bound[onset:]==25.).all()
        # A saved 25 means no software limit *unless* the configured
        # voluntary interval is active and actually requests that value.
        # In particular, do not silently clamp disabled software channels.
        tlead=.001*lead
        first=max(0.,tlead-spec.prep_s)
        active=(ms<lead)&(ms*.001>=first-1.e-10)&(spec.prep_s>0)
        reference=np.full(n,25.)
        width=min(tlead-first,spec.smooth_s)
        goal=min(cap,getattr(spec,'virtual_Nm',25.))+spec.prep_extra
        if active.any():
            zz=np.array([F.blend((j*.001-first)/width) for j in ms[active]]) if width>0. else 1.
            reference[active]=np.minimum(25.,spec.voluntary+zz*(goal-spec.voluntary))
        assert np.max(abs(reference-bound))<1.e-8
        bound=np.where(active,bound,np.inf)
        if 'command_cap' in a:
            extra=a['command_cap']
            assert (extra[:onset]==25.).all() and not a['post_clipped'][:onset].any()
            target=spec.virtual_Nm if cap>spec.virtual_Nm else 25.
            assert (extra[onset:]==target).all()
            bound=np.minimum(bound,np.where(extra<25.,extra,np.inf))
        expected_input=np.clip(wanted,-bound[:,None],bound[:,None])
        software_error=float(abs(input_tau-expected_input).max())
        assert software_error<1.e-8
        counts=np.max(abs(wanted-expected_input),axis=1)>1.e-7
        assert np.array_equal(counts[:onset],a['pre_clipped'][:onset])
        if 'command_cap' in a:
            assert np.array_equal(counts[onset:],a['post_clipped'][onset:])
            assert int(counts[onset:].sum())==z['anticipation']['software_after_steps']
        else:assert not counts[onset:].any()
        pre_count=int(counts[:onset].sum())
        assert pre_count==z['anticipation']['pre_clip_steps']
    state_start=np.r_[q[0],a['qvel'][0]]
    if not np.array_equal(reftrace,state_start):raise ValueError('Different branch state')
    gravity=world.r.m.opt.gravity
    height=-(q[:,36:39]-q[0,36:39])@gravity/np.linalg.norm(gravity)
    tail=round(F.HOLD/F.DT)
    if z['held_3s']:
        assert n==round((F.DURATION-F.GATE)/F.DT)
        assert abs(a['qvel'][-tail:,35]).max()<=.010
        assert abs(a['qvel'][-tail:,36]).max()<=.020
        assert np.ptp(q[-tail:,36:38],axis=0).max()<=.020
    if z['strict']:
        assert z['held_3s'] and z['original_strict'] and height[-tail:].min()>=.500-1.e-10
        assert a['N'][:,:3].sum(axis=1).min()>=10.
        assert a['N'][:,3:5].sum(axis=1).min()>=10.
        assert a['N'][:,5].min()>=10. and a['N'][:,6].max()<=1.e-5
        assert a['qmargin'].min()>=-1.e-6 and abs(q[:,37]).max()<=.100
        assert (np.maximum.accumulate(q[:,36])-q[:,36]).max()<=.020
        if mode=='hands':assert a['N'][:,2].max()<=1.e-5
        else:
            k=(t>=max(F.GATE+lead*.001,28.52)-1.e-9)&(t<41.44-1.e-9)
            assert a['N'][k,2].sum()>=a['N'][k,:2].sum()
    old_err=None
    if meta['policy'] in ('standard','clip') and lead in (0,4324):
        root=C.OUTCAP if meta['policy']=='standard' else C.OUTCAP.parent/'caps_unaware'
        tag='at_gate' if not lead else 'prepared'
        prior=F.trace(root/(tag+'_c%02d.json'%cap),mode)
        if prior.is_file():
            with np.load(prior) as old:
                k=min(len(old['t']),n,round((33.50-F.GATE)/F.DT))
                old_err=max(float(abs(a[x][:k]-old[x][:k]).max()) for x in ('t','qpos','qvel','ctrl','tau','N'))
                if old_err>1.e-7:raise ArithmeticError(('Reference mismatch',file.name,mode,old_err))
    return dict(trial=file.stem,mode=mode,integrator_replay_error=audit['max_abs_error'],
        cap_command_error=hard_error,voluntary_command_error=software_error,software_clip_steps=pre_count,
        baseline_before_33p5s_error=old_err,steps=n,passed=z['strict'])

def main(partial=False):
    world=F.World()
    C.verify_state(world.r.m,world.r.d,world.state)
    qv=np.r_[world.r.d.qpos,world.r.d.qvel]
    results=[]
    for file in sorted(F.ROOT.glob('*_d????_c??.json')):
        meta=F.read(file)
        dest=F.ROOT/'checks'/file.name
        if partial and (not dest.is_file() or dest.stat().st_mtime<file.stat().st_mtime):continue
        for mode in meta['branches']:
            results.append(verify(file,mode,world,qv))
    tag='verify_partial' if partial else 'verify'
    totals=dict(replays=len(results),branch_sha=F.SHARED,
        max_replay_error=max(x['integrator_replay_error'] for x in results),
        max_cap_error=max(x['cap_command_error'] for x in results),
        max_voluntary_error=max(x['voluntary_command_error'] for x in results),
        early_references_checked=sum(x['baseline_before_33p5s_error'] is not None for x in results))
    print(totals,flush=True)
    F.dump(F.ROOT/(tag+'.json'),dict(**totals,results=results))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--partial',action='store_true')
    main(ap.parse_args().partial)
