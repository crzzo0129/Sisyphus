"""Geometry projection for the controller reference only. It cannot modify a live state."""
from turn_control import *

def fit_shell(p,task,mo,bias=0.,allow=.004,correct=.8,side=None):
    t,q,u=curve(p,task,mo)
    rr=Scene(task,False)
    names=['chest_pad','back_guard','right_guard' if task.shoulder else 'right_shoulder_roll_link']
    ids=[rr.m.geom(k).id for k in names if k in rr.geoms]
    q[:,37]=bias
    d=rr.d;m=rr.m
    for k,z in enumerate(q):
        original=z[20:22].copy()
        for _ in range(3):
            d=rr.forward(z)
            distances=[rr.gap(i,.2) for i in ids]
            i=ids[int(np.argmin(distances))]
            gap,cp,n=rr.closest(i)
            mj.mj_jac(m,d,rr.jp,None,cp,m.geom_bodyid[i])
            direction=n@rr.jp[:,19:21]
            mag=max(np.dot(direction,direction),.01)
            delta=direction*(gap+mo.press)/mag
            if side is not None:
                fac=side(k,t[k],i,rr)
                lat=rr.jp[1,19:21]
                corr=lat-direction*(direction@lat)/mag
                delta+=corr*fac/max(.01,np.dot(corr,corr))
            z[20:22]+=delta
            if abs(gap+mo.press)<.000001:break
        z[20:22]=original+np.clip(z[20:22]-original,-allow/.28,allow/.28)*correct
        u[k,13:15]+=z[20:22]-original
    return t,q,u
