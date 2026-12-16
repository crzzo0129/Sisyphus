"""Checkpoints strictly for accelerating controller searches.

Every published trajectory runs anew from reset in a single integration.
"""
from hybrid_scene import *
FLAG=mj.mjtState.mjSTATE_INTEGRATION
def export(m,d):
    state=np.empty(mj.mj_stateSize(m,FLAG))
    mj.mj_getState(m,d,state,FLAG)
    return state

def verify_state(m,d,state):
    mj.mj_setState(m,d,state,FLAG)
    assert np.array_equal(export(m,d),state)

def cook():
    sc,g,k,o=getcase()
    m=hybrid(sc,o)
    ref=Hands(g,sc,o)
    ctl=Safe(m,sc,g,k,ref)
    d=ctl.init()
    a=np.load(OUT/'coupled_12_y8.npz')
    states=[]
    for i in range(3401):
        t=i*sc.dt
        if i%100==0:
            delta=np.max(abs(d.qpos-a['qpos'][i]))
            print('t',t,'dx',round(d.qpos[36]-g.px-g.bx,4),'max qdiff vs w/head',delta,flush=True)
            states.append(export(m,d))
        mj.mj_forward(m,d)
        d.ctrl[:]=ctl.action(d,t)
        mj.mj_step(m,d)
    np.savez_compressed(OUT/'bridge_seed_tmp.npz',times=np.arange(len(states))*.2,states=states,qref=ctl.qref)
if __name__=='__main__':cook()
