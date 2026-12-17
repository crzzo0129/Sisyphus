"""Check sole randomization against independently compiled summit plants."""
from dataclasses import replace
import numpy as np,torch,argparse
from .model import build
from .engine import Single,Engine
from .test_course import pair
from .ensemble import clone_fields,draw,grip,resistance,shoe_pairs
from .crest_scene import training_facets
from .task import make_task

def verify(name,n=12,gpu=False):
    ctrl,task=pair(name)
    cfg=training_facets(ctrl)
    m=build(cfg)
    rng=draw(cfg,n,0.,1.15,709)
    roll=resistance(cfg,n,1.5,246)
    shoe=grip(cfg,n,.715,956)
    assert shoe[0]==cfg.shoe_mu and max(shoe[1:])<cfg.shoe_mu and min(shoe)>.715
    domain=(*rng,roll,shoe)
    ids=shoe_pairs(m)
    assert len(ids)==2*len(cfg.course['shapes'])
    values=clone_fields(m,*domain)
    x=clone_fields(m,*rng,None,shoe)['pair_friction']
    np.testing.assert_allclose(x[:,ids],values['pair_friction'][:,ids])
    x[:,ids,:2]=m.pair_friction[ids,:2]
    np.testing.assert_array_equal(x,np.broadcast_to(m.pair_friction,x.shape))
    zero=clone_fields(m,*rng,roll)
    for key,val in zero.items():np.testing.assert_array_equal(val[0],values[key][0])
    envs=[]
    for i in range(n):
        full=replace(cfg,mass=rng[1][i],rolling=roll[i],shoe_mu=shoe[i])
        native=build(full)
        for k,F in values.items():
            y=native.opt.gravity if k=='gravity' else getattr(native,k)
            np.testing.assert_allclose(F[i],y,rtol=1.e-9,atol=1.e-9)
        if gpu:
            e=Single(native,cfg.dt,True)
            envs.append(make_task(e,cfg,task))
    print(n,'independent MuJoCo models,',len(ids),'pairs',min(shoe),max(shoe))
    if not gpu:return
    eng=Engine(cfg,n,'cuda',pressure=True,domain=domain)
    p=make_task(eng,cfg,task)
    f=eng.wp.to_torch(eng.wm.pair_friction)
    np.testing.assert_allclose(f.cpu().numpy(),values['pair_friction'],rtol=2e-7)
    for phase in [0.,.19,.298,.35,.395,.42,.58,.77,.92]:
        task.start_phase=phase
        p.reset_all(True)
        p.step(torch.zeros(n,29,device='cuda'),False)
        for a in envs:
            a.reset_all(True)
            a.step(torch.zeros(1,29),False)
        q=np.concatenate([a.eng.qpos.numpy() for a in envs])
        force=np.concatenate([a.eng.gauge.force.numpy() for a in envs])
        err=abs(q-eng.qpos.cpu().numpy()).max()
        gpu_force=eng.gauge.force.cpu().numpy()
        diff=np.abs(force[:,:,:24]-gpu_force[:,:,:24])
        where=np.unravel_index(diff.argmax(),diff.shape)
        force_err=np.abs(force[:,:,:24].sum(1)-gpu_force[:,:,:24].sum(1))*.002
        print('phase',phase,'peak position error',err,'force N',diff.max(),'p0',diff[:,0].max(),
              'peak',tuple(map(int,where)),'cpu',force[where],'gpu',gpu_force[where],
              'peak impulse error Ns',force_err.max())
        assert err<.0015 and eng.check()

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--name',default='tower19')
    a.add_argument('--gpu',action='store_true')
    a.add_argument('--n',default=12,type=int)
    verify(**vars(a.parse_args()))
