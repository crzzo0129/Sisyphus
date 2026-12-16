"""Small acceleration biases expressed solely as offsets to joint position targets."""
from mission import Cycle,schedule,linearize_route,simulate
import numpy as np

def bump(t,start,up,down,stop):
    x=np.clip((t-start)/(up-start),0.,1.)
    y=np.clip((t-down)/(stop-down),0.,1.)
    return x*x*(3-2*x)*(1.-y*y*(3-2*y))

def acceleration(a,coefficients):
    t=a.step*np.arange(a.N)
    w=bump(t,.19,.59,1.53,2.07)
    f=bump(t,.03,.30,.67,.94)
    g=bump(t,.62,.89,1.04,1.32)
    h=bump(t,1.03,1.26,1.70,2.29)
    M=np.zeros((11,a.N,29))
    M[0,:,14]=.050*w
    M[1,:,14]=.050*f
    M[2,:,14]=.050*g
    M[3,:,14]=.050*h
    M[4,:,12]=-.27*w*a.q[:,19]
    M[5,:,13]=-.32*w*a.q[:,20]
    M[6,:,0]=M[6,:,6]=.022*w
    M[7,:,4]=M[7,:,10]=.047*w
    M[8,:,3]=M[8,:,9]=.017*w
    M[9,:,12]=.035*f
    M[10,:,14]=.026*bump(t,1.47,1.90,2.31,3.03)
    return np.tensordot(np.asarray(coefficients),M,axes=(0,0))

def prepare_profile(spec):
    s=Cycle(spec['name'],dt=spec['dt']).shell(spec['soft'])
    a=schedule(s,spec['cycles'],spec['before'],spec['seconds'] or spec['after'],bridge_name=spec['bridge'])
    if spec.get('padding') and spec.get('refit_padding'):a.padding(**spec['padding'])
    linearize_route(a,spec['epsilon'])
    if spec.get('padding') and not spec.get('refit_padding'):a.padding(**spec['padding'])
    a.riccati(repeats=1,**{k:spec[k] for k in ('reg','feet','ball','ankle')})
    a.feed*=spec['affine']
    if spec.get('gauge'):a.K[:,:,0]-=spec['gauge']*(a.K[:,:,0]+a.K[:,:,35])
    a.feed+=acceleration(a,spec['acceleration_bias'])
    if spec.get('impratio'):
        a.m.opt.impratio=spec['impratio']
    if spec.get('initial_compression_m'):
        q,v=a.x0
        q=q.copy()
        q[36]-=spec['initial_compression_m']
        a.x0=q,v
    return a

def rollout(spec,out):
    a=prepare_profile(spec)
    r,z,record=simulate(a,name=out)
    return a,r,z,record
