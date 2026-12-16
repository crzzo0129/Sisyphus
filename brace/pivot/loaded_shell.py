"""Offline sphere-reference alignment for shoulder and torso contact."""
from turn_control import *

def shell_curve(p,t,mo,y=-.010,rise=.046,finish=.012,start=.33,peak=.55,end=.72,
         compression=.00090,flex=0.):
    tm,q,u=curve(p,t,mo)
    r=(tm-mo.start)/mo.move
    target=y+rise*smooth((r-start)/(peak-start))+(finish-y-rise)*smooth((r-peak)/(end-peak))
    s=Scene(t,False);m,d=s.m,s.d
    candidates=[m.geom(k).id for k in ['chest_pad','back_guard','right_shoulder_roll_link','right_shoulder_yaw_link']]
    q[:,37]=target
    for k,z in enumerate(q):
        for it in range(3):
            s.forward(z)
            gaps=np.array([s.gap(g) for g in candidates])
            i=np.argmin(gaps);cp=candidates[i]
            gap,pnt,n=s.closest(cp)
            depth=compression
            if np.count_nonzero(gaps<.0010)>1:depth-=.00014
            err=(gap+depth)/max(n[0],.7)
            if it==0 and flex:
                mj.mj_jac(m,d,s.jp,None,pnt,m.geom_bodyid[cp])
                j=n@s.jp[:,19:21]
                shift=flex*err*j/(.004+j@j)
                z[20:22]+=shift;u[k,13:15]+=shift
            else:
                z[36]-=err
                if abs(err)<1e-7:break
    return tm,q,u
