"""Cubic references for full-state feedback. The live ball and feet stay free."""
from step_sequence import *

def curves(t,q,u,motion,task):
    # The stored endpoint quaternions have a continuous sign convention.
    n=round((motion.start+motion.move+motion.settle)/task.tick)
    tim=np.arange(n)*task.tick
    src=np.clip((tim-motion.start)/motion.move,0.,1.)*t[-1]
    mid=np.clip((tim+task.tick*.5-motion.start)/motion.move,0.,1.)*t[-1]
    spl=CubicSpline(t,q,bc_type='clamped')
    pos=spl(src);act=CubicSpline(t,u,bc_type='clamped')(mid)
    pos[:,3:7]/=np.linalg.norm(pos[:,3:7],axis=1)[:,None]
    pos[:,2]-=motion.sole;pos[:,36]-=motion.press;pos[:,38]-=motion.floor
    return tim,pos,act

def control_from_nodes(task,t,q,u,motion):
    gen=lambda p,t0,m:curves(t,q,u,m,t0)
    a=StepControl(task,None,motion,gen=gen)
    a.idtorso=a.m.geom('back_guard').id
    a.v[:,39]=a.v[:,35]/R
    a.v[:,38]=-a.v[:,36]/R
    a.vstart=a.v.copy()
    a.setkeys()
    return a.fit().references()
