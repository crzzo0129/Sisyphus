"""An ablation must be paired in physics as well as in its nominal reference."""
from dataclasses import replace
import torch
from .test_course import pair
from .model import build
from .engine import Single
from .task import make_task

def test(summit=False,gentle=False,high=0):
    torch.set_num_threads(1)
    sc,task=pair('relay17' if summit else 'ramp16')
    alternate='summit_palm17' if summit else 'hands16'
    if gentle:
        assert summit
        sc,task=pair('soft17')
        alternate='softPalm'
    if high:
        assert summit and not gentle
        sc,task=pair({18:'sharp18',19:'tower19'}[high])
        alternate={18:'sharpPalm',19:'towerPalm'}[high]
        task=replace(task,deck_weight=1.,contact_window=1)
    if summit:task=replace(task,landing=.75,reserve=.035,mobility=1.35)
    settings=[task,replace(task,motion=alternate),replace(task,alternate=alternate)]
    def create(t):
        return make_task(Single(build(sc),sc.dt,True),sc,t)
    a,b,mix=map(create,settings)
    print('last causal tick',mix.choice_deadline,mix.choice_deadline*.02,flush=True)
    assert (mix.choice_deadline==(725 if high==19 else 763) if summit else 739<=mix.choice_deadline<750)
    for phase in (0.,.35,.42,.65,.78,.865,.867,.871,.98):
        for k,src in enumerate([a,b]):
            mix.cfg.branch=k
            mix.cfg.start_phase=src.cfg.start_phase=phase
            mix.reset_all(True)
            src.reset_all(True)
            for env in (src,mix):
                env.velocity_ema.fill_(.21)
            assert torch.equal(src.observe(),mix.observe())
            for t in range(3):
                u=torch.cos(.2*t+torch.arange(29)[None])*.01
                r0=src.step(u,reset=False)[0]
                r1=mix.step(u,reset=False)[0]
                assert torch.equal(r0,r1)
                assert torch.equal(src.eng.qpos,mix.eng.qpos)
                assert torch.equal(src.observe(),mix.observe())
    mix.cfg.start_phase=.0
    mix.reset_all(True)
    mix.phase.fill_(mix.choice_deadline-1)
    def snap():
        return (mix.eng.qpos.clone(),mix.eng.qvel.clone(),mix.prev.clone(),mix.observe())
    x=snap()
    mix.choose(False)
    assert all(torch.equal(u,v) for u,v in zip(x,snap()))
    mix.phase.fill_(mix.choice_deadline+1)
    try:mix.choose(True)
    except ValueError:pass
    else:raise AssertionError('late branch switch allowed')
    print('Paired and single-reference commands, sensor signals and dynamics agree.')
if __name__=='__main__':
    test()
    test(True)
    test(True,True)
    test(True,high=18)
    test(True,high=19)
