"""Recover stabilizing local feedback around the *measured* 50 Hz turn.

Run python brace/pivot/gain_map.py long30. The output is a controller
ingredient, not a simulator state or an applied wrench. Coordinates match
brace/cycle_track.py. Global sphere orientation is a gauge.
"""
from run_long import build_long,load_case
import argparse,hashlib,json,os
from pathlib import Path
import numpy as np
import mujoco as mj

def build(name):
    assert name in ('long30','march30','brisk30','clear30')
    root=Path(__file__).resolve().parents[2]/'stone'
    ref=root/('cycle_'+name+'.json')
    cases={'march30':'march30'}
    if name=='march30':
        from run_dual_entry import dual_controller
        s,servos=dual_controller(load_case(cases[name]))
    else:
        # The guarded run kept the long30 gains and tick indices. Its sampled
        # measured trajectory incorporates both the modified shoulder target
        # and the changed sphere-ground pair. Recompute the servo derivative
        # on those measured states below.
        s,servos=build_long(load_case('long30' if name=='clear30' else name))
    raw=ref.read_bytes()
    z=json.loads(raw)
    q=np.array(z['q']);v=np.array(z['v'])
    n=len(q)
    print('Frames:',s.N,n,flush=True)
    assert s.N==n and s.K.shape==(n,29,82)
    # Linearize the landing servos around the actual trajectory. Linear
    # velocity and ankle orientation enter the same joint position command
    # as the balance correction. The setpoint and feedforward account for
    # the nominal load, so apply only the derivative to any deviation.
    G=np.zeros_like(s.K)
    for i in range(n):
        c=servos[np.searchsorted(s.cuts,i,side='right')]
        p,vel,A,J=s.poses(q[i],v[i])
        for side in range(2):
            t=s.land[i,side]
            win=min(1.,max(0.,(c.before+t)/.08),max(0.,(c.after-t)/.08))
            weight=max(c.swing*s.swing[i,side],win)
            if weight<=.0001:continue
            sl=slice(side*6,side*6+6)
            geom=s.feet[side]
            mj.mj_jac(s.m,s.fd,s.jp,s.jr,p[side],s.m.geom_bodyid[geom])
            scale=weight/s.m.actuator_gainprm[sl,0]
            arm=J[side].T.copy()
            arm[4:]*=c.ankle
            kp=np.array([c.kxy,c.kxy,c.kz])
            kd=np.array([c.dxy,c.dxy,c.kv])
            f=(kp*(s.F0[i,side]-p[side])+kd*(s.Fv[i,side]-vel[side]))*weight
            f[2]-=win*c.push
            arm[:,abs(f)>=c.cap]=0.
            G[i,sl,:41]=scale[:,None]*(arm*kp)@s.jp
            G[i,sl,41:]=scale[:,None]*(arm*kd)@s.jp
            if c.tilt:
                R=A[side].T@s.jr
                G[i,side*6+4,:41]+=scale[4]*c.tilt*R[1]
                G[i,side*6+5,:41]+=scale[5]*.2*c.tilt*R[0]
    for k in (G,s.K):assert np.isfinite(k).all()
    dest=root/('gain_'+name+'.npz')
    tmp=dest.with_suffix('.'+str(os.getpid())+'.npz')
    np.savez_compressed(tmp,K=s.K.astype('f'),D=G.astype('f'),source=hashlib.sha256(raw).hexdigest())
    os.replace(tmp,dest)
    print(dest.name,dest.stat().st_size,abs(s.K).max(),abs(G).max())
if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('case',nargs='?',default='long30')
    build(args.parse_args().case)
