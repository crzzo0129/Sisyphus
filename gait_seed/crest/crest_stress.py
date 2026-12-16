"""Single-factor, no-retuning tests for the complete 30 kg crest maneuver.

These are full 500-Hz restart screens. The screening score is intentionally
separate from verification of all contacts and the raw-geometry distances.
"""
from run_crest import selected,variants,poses
from gesture import use
from drive import *
from steep_robust import tests

def preset(key):
    if key=='17b':
        p,f,r=selected('17b')
    elif key=='18e':
        p0,_,_=selected('18a')
        p=replace(p0,predict=.51,deck_goal=.305)
        f,r=0,11
    else:raise KeyError(key)
    return p,variants('elbow')[f],poses()[r]

def reset_controller(p,finish,pose,changes):
    sim,land,arms=use(p,finish)
    arms.change(pose)
    initial=asdict(sim.nominal)
    if set(changes)-{'mass','rolling','mu_sole','mu_palm'}:raise ValueError('Unsupported change.')
    actual=replace(sim.scene,**changes)
    if actual!=sim.scene:
        physical=make(sim.surface,actual)
        assert np.array_equal(sim.m.opt.gravity,physical.opt.gravity)
        assert labels(physical,sim.surface)==sim.labels
        state=sim.d
        sim.scene=actual;sim.m=physical
        sim.d=mj.MjData(physical)
        sim.d.qpos[:]=state.qpos;sim.d.qvel[:]=state.qvel;sim.d.ctrl[:]=state.ctrl
        mj.mj_forward(physical,sim.d)
    assert asdict(sim.nominal)==initial
    assert np.all(sim.d.qvel==0.)
    assert sim.ctl.cfg.mass==30. and sim.ctl.cfg.rolling==.015
    return sim,initial

def score(n,sim,x,r):
    q=x['qpos'];v=x['qvel'];dt=sim.scene.dt
    mask=x['t']>=x['t'][-1]-1.+dt*.5
    surface=sim.surface
    # The final crossing of 5 deg happens on a circular cap. Projection
    # against that exact radial line gives the same predicate as project().
    ang=math.radians(5.-sim.scene.slope)
    tangent=np.array([math.cos(ang),0.,math.sin(ang)])
    loaded=(q[:,36:39]-surface.center)@tangent<=0.
    hand=x['pad_N'].sum(axis=2)
    foot=x['sole_metrics'][:,:,0]
    path=np.array([surface.project(a) for a in q[:,36:39]])
    advance=path-sim.scene.R*np.array([surface.angle(s) for s in path])
    body_m_s=np.linalg.norm(v[mask,:3],axis=1).max()
    ball_m_s=np.linalg.norm(v[mask,35:38],axis=1).max()
    spin=np.linalg.norm(v[mask,38:41],axis=1).max()
    weak=int(np.sum(hand[loaded].max(axis=1)<10.))
    minhand=float(hand[loaded].max(axis=1).min())
    rollback=float((np.maximum.accumulate(advance)-advance).max())
    limits=sim.m.jnt_actfrcrange[1:30]
    projected=sim.m.actuator_gainprm[:,0]*(x['ctrl']-q[:,7:36])
    ratio=np.maximum(projected/limits[:,1],projected/limits[:,0])
    complete=bool(r['complete'] and r['ball_onto_deck_m']>.72 and r['pelvis_onto_deck_m']>.15
                 and r['max_ball_lateral_m']<.10 and r['unexpected_N']<1.e-5 and rollback<.020 and
                 ball_m_s<.005 and body_m_s<.005 and spin<.015 and hand[mask].max()<1.e-6 and
                 foot[mask].min()>20. and r['min_joint_rad']>0.)
    strict=bool(complete and minhand>=10. and foot.sum(axis=1).min()>10. and r['max_gap_mm']<.001 and
               r['min_knee_rad']>.15 and ratio.max()<1.-1.e-8)
    return dict(trace=n,end_s=r['duration_s'],max_lateral_m=r['max_ball_lateral_m'],
                rollback_mm=1000.*rollback,progress_m=float(advance[-1]-advance[0]),
                raw_min_joint_rad=r['min_joint_rad'],min_knee_rad=r['min_knee_rad'],
                max_projected_command_fraction=float(ratio.max()),min_hand_ge5_N=minhand,
                weak_hand_frames=weak,min_pair_foot_N=float(foot.sum(axis=1).min()),
                min_end_single_foot_N=float(foot[mask].min()),max_unplanned_N=r['unexpected_N'],
                max_ball_separation_mm=r['max_gap_mm'],
                end_peak_ball_mm_s=1000.*float(ball_m_s),end_peak_base_mm_s=1000.*float(body_m_s),
                final_ball_progress_on_deck_m=r['ball_onto_deck_m'],
                final_pelvis_progress_on_deck_m=r['pelvis_onto_deck_m'],
                finished_and_still=complete,continuous_screen=strict)

def run(tag,recipe,change):
    if (OUT/(tag+'.npz')).exists():raise FileExistsError(tag)
    p,f,r=preset(recipe)
    sim,assumed=reset_controller(p,f,r,change)
    data=sim.run()
    out=save(tag,p,sim,data)
    out.update(finish=asdict(f),recovery=asdict(r),nominal_controller=assumed,
             changed_physics=change,recipe=recipe,score=score(tag,sim,data,out['results']))
    (OUT/(tag+'.json')).write_text(json.dumps(out,indent=2),encoding='utf8')
    return dict(recipe=recipe,changed=change,**out['score'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('--recipe',choices=('17b','18e'),default='17b')
    p.add_argument('--indices',type=int,nargs='+',default=list(range(8)))
    a=p.parse_args();experiments=tests('load')+tests('compound')+[{}]
    OUT.mkdir(exist_ok=True)
    with (OUT/(a.tag+'.jsonl')).open('x',encoding='utf8') as stream:
        for index in a.indices:
            ret=run(a.tag+f'_{index:02d}',a.recipe,experiments[index])
            stream.write(json.dumps(ret)+'\n');stream.flush()
