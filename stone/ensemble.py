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

def resistance(cfg,n,span_mm,seed):
    """Stratified rolling-friction length in metres, fixed per world."""
    d=.001*span_mm
    if not 0.<d<cfg.rolling:raise ValueError("Roll length must stay positive")
    rng=np.random.default_rng(seed)
    r=cfg.rolling+d*(2.*(rng.permutation(n)+rng.random(n))/n-1.)
    r[0]=cfg.rolling
    return r

def grip(cfg,n,lower,seed):
    """Shoe traction sampled once per world, with an exact nominal world."""
    if not 0.<lower<cfg.shoe_mu or n<2:raise ValueError('Check friction interval')
    rng=np.random.default_rng(seed)
    values=lower+(cfg.shoe_mu-lower)*(rng.permutation(n-1)+rng.random(n-1))/(n-1)
    return np.r_[cfg.shoe_mu,values]

def shoe_pairs(m):
    feet=[m.geom(s+'_foot').id for s in ('left','right')]
    ids=[]
    for j,(a,b) in enumerate(zip(m.pair_geom1,m.pair_geom2)):
        if a in feet and m.geom_bodyid[b]==0 or b in feet and m.geom_bodyid[a]==0:
            g=b if a in feet else a
            assert m.geom(g).name=='floor' or m.geom(g).name.startswith('grade_')
            assert m.pair_dim[j]==3
            ids.append(j)
    assert len(ids)>=2 and len(ids)%2==0
    return ids

def clone_fields(m,slopes,masses,rolling=None,shoe=None):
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
    if rolling is not None:
        # In this model the only 6-D contact pairs are sphere vs each
        # segment of static ground, including all Warp training facets.
        ids=np.flatnonzero(m.pair_dim==6)
        ball=m.geom('stone').id
        assert len(ids)>0 and len(rolling)==len(masses)
        for j in ids:
            a,b=m.pair_geom1[j],m.pair_geom2[j]
            ground=b if a==ball else a
            assert ball in (a,b) and m.geom_bodyid[ground]==0
            assert m.geom(ground).name=='floor' or m.geom(ground).name.startswith('grade_')
        x=np.broadcast_to(m.pair_friction,(len(rolling),m.npair,5)).copy()
        x[:,ids,3:5]=rolling[:,None,None]
        out['pair_friction']=x
    if shoe is not None:
        ids=shoe_pairs(m)
        if len(shoe)!=len(slopes) or np.min(shoe)<=0.:raise ValueError('Shoe coefficients')
        if 'pair_friction' not in out:
            out['pair_friction']=np.broadcast_to(m.pair_friction,(len(shoe),m.npair,5)).copy()
        out['pair_friction'][:,ids,:2]=np.asarray(shoe)[:,None,None]
    return out

def assign(eng,domain):
    """Install arrays before recording the CUDA graph."""
    wp,wm=eng.wp,eng.wm
    slopes,masses,*extra=domain
    assert len(slopes)==eng.n==len(masses)
    for name,a in clone_fields(eng.m,slopes,masses,*extra).items():
        dst=wm.opt if name=='gravity' else wm
        old=getattr(dst,name)
        array=wp.array(np.ascontiguousarray(a,np.float32),dtype=old.dtype,device=old.device)
        assert array.shape==(eng.n,)+old.shape[1:],(name,array.shape,old.shape)
        setattr(dst,name,array)
    if len(extra)>1:print('DOMAINS shoe',extra[1].min(),extra[1].max(),flush=True)
    if extra and extra[0] is not None:print('DOMAINS rolling (m)',extra[0].min(),extra[0].max(),flush=True)
    print('DOMAINS slope',slopes.min(),slopes.max(),'mass',masses.min(),masses.max(),flush=True)

def check():
    from .model import Scene,build
    cfg=Scene(slope=13.,mass=31.)
    m=build(cfg)
    slopes,masses=draw(cfg,13,4,8,644)
    rolling=resistance(cfg,13,3.,648)
    values=clone_fields(m,slopes,masses,rolling)
    for i,(s,w) in enumerate(zip(slopes,masses)):
        target=build(replace(cfg,slope=s,mass=w,rolling=rolling[i]))
        for name,field in values.items():
            ref=target.opt.gravity if name=='gravity' else getattr(target,name)
            np.testing.assert_allclose(ref,field[i],rtol=5.e-10,atol=5.e-10)
    print('All 13 sampled models match independently compiled native arrays.')
if __name__=='__main__': check()
