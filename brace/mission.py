"""Simulate full rest, acceleration, periodic push, braking and hold at 50 Hz.

No reset occurs at a segment boundary. One finite-horizon TVLQR spans the entire
route, using a cached linearization of identical periodic segments.
"""
from bridge import *
from drive import *
from copy import copy

def interpolate(s,name):
    b,y=Bridge.load(s,name)
    a=b.evaluate(y,True)
    m=s.m
    q=a['qpos'];v=a['qvel'];u=a['ctrl']
    v[-1]=b.vel0
    N=round(b.T/s.step)
    dq=np.empty_like(q)
    for k in range(len(q)):
        nxt=q[k].copy()
        mj.mj_integratePos(m,nxt,v[k],1.e-6)
        dq[k]=(nxt-q[k])*(b.sign*1.e6)
        dq[k,39:43]=0.
    cq=CubicHermiteSpline(b.t,q,dq)
    cu=CubicSpline(b.t,u,bc_type='natural')
    def pose(t):
        x=cq(t)
        mj.mj_normalizeQuat(m,x)
        return x
    def velocity(t):
        out=np.zeros(41)
        eps=1.e-6
        if t<1.e-7:return out
        if t>b.T-1.e-7:return b.vel0.copy()
        mj.mj_differentiatePos(m,out,b.sign*eps*2,pose(t-eps),pose(t+eps))
        out[39]=out[35]/R
        return out
    if b.sign==1:t=np.arange(N+1)*s.step
    else:t=b.T-np.arange(N+1)*s.step
    Q=np.stack([pose(ti) for ti in t])
    V=np.stack([velocity(ti) for ti in t])
    U=np.clip(cu(.5*(t[1:]+t[:-1])),s.low,s.high)
    Q+=s.q[0]-s.pose(0.)
    ustat=np.clip(u[0],s.low,s.high)
    return Q,V,U,ustat

def schedule(s,cycles=4,before=.6,after=2.4,approach=True,brake=True,bridge_name=None):
    a=copy(s)
    q=[];v=[];u=[];keys=[];segments={}
    prefix=bridge_name or s.name
    first,last=prefix if isinstance(prefix,(tuple,list)) else (prefix,prefix)
    def add(tag,Q,V,U):
        assert len(Q)==len(V)==len(U)
        segments[tag]=[len(q),len(q)+len(Q)]
        q.extend(Q);v.extend(V);u.extend(U)
        keys.extend([(tag,k) for k in range(len(Q))])
    def still(tag,q,v,u,count):
        n=int(round(count/s.step))
        add(tag,np.tile(q,(n,1)),np.tile(v,(n,1)),np.tile(u,(n,1)))
        if n>0:keys[-n:]=[(tag,0)]*n
    if approach:
        Q,V,U,ustat=interpolate(s,first+'_start')
        still('wait',Q[0],V[0],ustat,before)
        add('approach',Q[:-1],V[:-1],U)
    G=np.tile(s.q,(cycles,1))
    offset=np.repeat(np.arange(cycles),s.N)[:,None]*s.shift
    G[:,[0,36]]+=offset
    add('gait',G,np.tile(s.v,(cycles,1)),np.tile(s.u,(cycles,1)))
    keys[-s.N*cycles:]=[('gait',k) for k in range(s.N)]*cycles
    if brake:
        post=np.load(DYNAMIC/(last+'_stop.npz'))
        trim=int(round(-float(post['phase'])/s.step)) if 'phase' in post else 0
        if trim>0:
            del q[-trim:];del v[-trim:];del u[-trim:];del keys[-trim:]
            segments['gait'][1]-=trim
        Q,V,U,ustat=interpolate(s,last+'_stop')
        Q[:,[0,36]]+=s.shift*cycles
        add('brake',Q[:-1],V[:-1],U)
        still('hold',Q[-1],V[-1],ustat,after)
    a.q,a.v,a.u=map(np.stack,(q,v,u))
    a.N=len(a.q)
    a.qstart=a.q.copy();a.vstart=a.v.copy();a.ustart=a.u.copy()
    a.x0=a.q[0].copy(),a.v[0].copy()
    a.K=np.zeros((a.N,29,82));a.feed=np.zeros_like(a.u)
    a.shift=s.shift*cycles
    a.keys=keys
    a.segments=segments
    a.cycles=cycles
    a.stationary=before,after
    return a

def linearize_route(a,epsilon=2e-7,power=None):
    cache={}
    tic=perf_counter()
    for i,k in enumerate(a.keys):
        if k in cache:continue
        methods=('power', 'power3','power7','power1','power0','power8') if power is None else power
        best=None;least=np.inf
        for method in methods:
            X=a.sample(i,method=method,epsilon=epsilon)
            peak=abs(X[0]).max()
            if peak<least:
                best=X;least=peak
            if peak<1000:break
        if least>1000:print('large derivative',k,least,flush=True)
        cache[k]=best
    a.A,a.B,a.drift=map(np.stack,zip(*(cache[k] for k in a.keys)))
    print(f'linearized {len(cache)} modes / {a.N} ticks in {perf_counter()-tic:.2f} s, peak A {abs(a.A).max():.1f}',flush=True)
    return cache

def simulate(a,name=None,verbose=0,show=True,**kwargs):
    rec=Trace(a)
    z=a.run(a.N*a.step,verbose=verbose,audit=rec,**kwargs)
    r=rec.report()
    A=rec.arrays()
    if show:
        for seg,(i,j) in a.segments.items():
            if i>=len(z['time']):continue
            hi=min(j,len(z['time']))
            sl=slice(i*a.k,hi*a.k)
            q=A['qpos'];v=A['qvel'];g=A['grf'][sl]
            xmove=q[hi*a.k,36]-q[i*a.k,36];dy=q[hi*a.k,37]-q[i*a.k,37]
            f=A['fn'][sl,0]
            print(seg,f"{(hi-i)*a.step:.2f}s dxy {xmove:.4f},{dy:.4f} vx-end {v[hi*a.k,35]:.4f}  chest {f.mean():.1f}/{f.max():.1f} N slip {1e3*A['slip'][sl].sum()/g[:,:,2].sum():.1f} mm/s",
                  f"du {abs(z['du'][i:hi]).max():.3f} lean {np.degrees(A['torso'][sl].mean()):.2f}°",flush=True)
    if name is not None:
        rec.save(name)
        extra=dict(segments=a.segments,control_s=a.step,cycles=a.cycles,
                   terminal_speed_mps=float(np.linalg.norm(A['qvel'][-1,35:38])),
                   terminal_1s_drift_mm=float(np.linalg.norm(A['qpos'][-1,36:39]-A['qpos'][max(-round(1/a.dt)-1,-len(A['qpos'])),36:39])*1e3))
        (DYNAMIC/(name+'_segments.json')).write_text(json.dumps(extra,indent=2))
    return r,z,rec

def mission(name,cycles=4,before=.6,after=2.4,eps=2e-7,soft=.018,reg=.4,dt=.002,out=None,show=True,
            bridge_name=None,approach=True,brake=True,**kwargs):
    s=Cycle(name,dt=dt).shell(soft)
    a=schedule(s,cycles,before,after,approach,brake,bridge_name)
    linearize_route(a,eps)
    a.riccati(repeats=1,reg=reg)
    r,z,rec=simulate(a,out,show=show,**kwargs)
    return a,r,z,rec

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--cycles',type=int,default=4)
    ap.add_argument('--before',type=float,default=.6)
    ap.add_argument('--after',type=float,default=2.4)
    ap.add_argument('--reg',type=float,default=.4)
    ap.add_argument('--soft',type=float,default=.018)
    ap.add_argument('--dt',type=float,default=.002)
    ap.add_argument('--eps',type=float,default=2.e-7)
    ap.add_argument('--out')
    ap.add_argument('--bridge')
    ap.add_argument('--verbose',type=int,default=0)
    ap.add_argument('--check',action='store_true')
    args=ap.parse_args()
    a,r,z,rec=mission(args.name,args.cycles,args.before,args.after,args.eps,args.soft,args.reg,
                   args.dt,args.out,bridge_name=args.bridge,verbose=args.verbose)
    if args.check and args.out:replay(args.out)
    print('min_angle_margin',r['min_joint_margin_rad'],'peak_tau',r['max_torque_ratio'])
