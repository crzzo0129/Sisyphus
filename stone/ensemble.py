"""Per-world constant slopes and free-ball masses, including inverse weights.

Each rollout uses constant gravity and mass. Randomization is not exposed in
the policy observation. No force is applied and no simulated state is edited.
"""
from dataclasses import replace
from pathlib import Path
import numpy as np

def draw(cfg,n,slope_span,mass_span,seed):
    if cfg.slope <= slope_span or cfg.mass <= mass_span or min(slope_span,mass_span)<0.:
        raise ValueError('domain must have positive slope and mass')
    rng=np.random.default_rng(seed)
    # Stratify the two marginals, shuffle them independently.
    def unif(a,d):
        return a+d*(2*(rng.permutation(n)+rng.random(n))/n-1)
    slopes=unif(cfg.slope,slope_span)
    masses=unif(cfg.mass,mass_span)
    slopes[0],masses[0]=cfg.slope,cfg.mass
    return slopes,masses

def clone_fields(m,slopes,masses):
    g=np.radians(slopes)
    gravity=-9.81*np.stack([np.sin(g),np.zeros_like(g),np.cos(g)],axis=-1)
    b=m.body('boulder').id
    scale=masses/m.body_mass[b]
    start=m.jnt_dofadr[m.joint('boulder_free').id]
    assert start+6==m.nv and m.body_parentid[b]==0
    out={'gravity':gravity}
    for key,inverse in [('body_mass',False),('body_subtreemass',False),('body_inertia',False),
                        ('body_invweight0',True),('dof_invweight0',True)]:
        orig=getattr(m,key)
        x=np.broadcast_to(orig,(len(slopes),*orig.shape)).copy()
        target=x[:,b] if key.startswith('body_') else x[:,start:]
        target*=((1/scale) if inverse else scale).reshape((-1,)+(1,)*(target.ndim-1))
        if key=='body_subtreemass':
            x[:,0]+=masses-m.body_mass[b]
        out[key]=x
    return out

def assign(eng,domain):
    """Install arrays before recording the CUDA graph."""
    wp,wm=eng.wp,eng.wm
    slopes,masses=domain
    assert len(slopes)==eng.n==len(masses)
    for name,a in clone_fields(eng.m,slopes,masses).items():
        dst=wm.opt if name=='gravity' else wm
        old=getattr(dst,name)
        array=wp.array(np.ascontiguousarray(a,np.float32),dtype=old.dtype,device=old.device)
        assert array.shape==(eng.n,)+old.shape[1:],(name,array.shape,old.shape)
        setattr(dst,name,array)
    print('DOMAINS slope',slopes.min(),slopes.max(),'mass',masses.min(),masses.max(),flush=True)

def check():
    from .model import Scene,build
    cfg=Scene(slope=13.,mass=31.)
    m=build(cfg)
    slopes,masses=draw(cfg,13,4,8,644)
    values=clone_fields(m,slopes,masses)
    for i,(s,w) in enumerate(zip(slopes,masses)):
        target=build(replace(cfg,slope=s,mass=w))
        for name,field in values.items():
            ref=target.opt.gravity if name=='gravity' else getattr(target,name)
            np.testing.assert_allclose(ref,field[i],rtol=5.e-10,atol=5.e-10)
    print('All 13 sampled models match independently compiled native arrays.')
if __name__=='__main__': check()
