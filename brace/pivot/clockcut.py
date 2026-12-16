"""Keep selected reference ticks and their gains. The simulation clock is unchanged."""
import numpy as np

def crop_reference(s,remove):
    indices=[];cuts=[0]+list(s.cuts)
    if len(remove)!=len(s.cuts):raise ValueError('Supply one pair for every phase')
    for i,(before,after) in enumerate(remove):
        if min(before,after)<0 or before+after>=cuts[i+1]-cuts[i]:raise ValueError('Invalid crop')
        if i==0 and before:raise ValueError('The original starting pose must be retained')
        indices.append(np.arange(cuts[i]+before,cuts[i+1]-after,dtype=int))
    ids=np.concatenate(indices)
    for name in ['u','q','v','K','feed']:setattr(s,name,getattr(s,name)[ids].copy())
    s.N=len(ids)
    s.tim=np.arange(s.N)*s.step
    s.cuts=np.cumsum([len(ii) for ii in indices])
    s.references()
    return s
