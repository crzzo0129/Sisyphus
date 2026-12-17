"""Sample faster joint references while retaining every 2 ms physics step."""
import numpy as np

def index_map(n,step,speed,shape='constant',begin=0.):
    x=np.arange(n)
    t=x*step+begin
    if shape=='constant':
        w=np.ones(n)
    elif shape=='ends':
        # Shorten the two side intervals of a shoulder transfer without
        # speeding up the mid-turn pressure exchange.
        a=np.clip((t-2.3)/.93,0.,1.)
        b=np.clip((t-6.8)/.92,0.,1.)
        w=1.-a*a*(3.-2*a)+b*b*(3.-2*b)
    elif shape=='late':
        b=np.clip((t-6.8)/.92,0.,1.)
        w=b*b*(3.-2*b)
    elif shape=='early':
        a=np.clip((t-2.3)/.93,0.,1.)
        w=1.-a*a*(3.-2*a)
    elif shape=='land':
        # Keep the two foot landings close to nominal timing.
        w=np.ones(n)
        for mark in [3.57,7.04]:
            a=np.clip((abs(t-mark)-.34)/.67,0.,1.)
            w=np.minimum(w,a*a*(3.-2*a))
    else:raise ValueError(shape)
    local=1./(1.+(speed-1.)*w)
    clock=np.r_[0.,np.cumsum(.5*(local[:-1]+local[1:]))]
    query=np.linspace(0.,clock[-1],round(clock[-1])+1)
    f=np.interp(query,clock,x)
    return f,np.gradient(f)

def retime(s,rules,feet=True):
    if not rules:return s
    slices={}
    for rule in rules:
        i=rule['stage']
        if i==0:raise ValueError('Preserve the original start')
        slices[i]=rule
    bounds=np.r_[0,s.cuts]
    streams={k:[] for k in ('q','v','u','K','feed')}
    for i,(lo,hi) in enumerate(zip(bounds[:-1],bounds[1:])):
        if i not in slices:
            for key in streams:streams[key].append(getattr(s,key)[lo:hi])
            continue
        plan=slices[i]
        idx,rate=index_map(hi-lo,s.step,plan['speed'],plan.get('shape','constant'),plan.get('begin',0.))
        ia=np.floor(idx).astype(int);ib=np.minimum(ia+1,hi-lo-1)
        for key in streams:
            values=getattr(s,key)[lo:hi]
            weight=(idx-ia).reshape((len(ia),)+(1,)*(values.ndim-1))
            sample=values[ia]+(values[ib]-values[ia])*weight
            if key=='v':sample*=rate[:,None]
            if key=='q':
                for col in (slice(3,7),slice(39,43)):
                    sample[:,col]/=np.linalg.norm(sample[:,col],axis=1,keepdims=True)
            streams[key].append(sample)
    for key,mats in streams.items():setattr(s,key,np.concatenate(mats))
    s.cuts=np.cumsum([len(v) for v in streams['q']])
    s.N=s.cuts[-1]
    s.tim=np.arange(s.N)*s.step
    if feet:s.references()
    return s
