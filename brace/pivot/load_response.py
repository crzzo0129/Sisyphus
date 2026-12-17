"""Compute a compensating joint-target schedule from one nominal contact trace."""
from scene import *
from scipy.ndimage import gaussian_filter1d
from turn_control import smooth
from margin import pulse

def linearize_support(s,nominal):
    """Compute two first-order load demands on the nominal model only."""
    m=s.m
    d=mj.MjData(m)
    body=m.body('pelvis').id
    bp=m.body_subtreemass[body]
    angle=np.deg2rad(s.task.slope)
    delta_g=np.pi/180.*9.81*bp*np.array([np.cos(angle),0.,-np.sin(angle)])
    ratio_slope=np.pi/180.*s.task.mass*np.cos(angle)/np.sin(angle)
    Jp=np.zeros((3,m.nv));Jr=np.zeros_like(Jp)
    with np.load(OUT/(nominal+'.npz')) as f:
        q=f['qpos'];v=f['qvel'];ctrl=f['ctrl'];foot=f['foot']
    d.qpos[:]=q[0];d.qvel[:]=v[0]
    assert len(ctrl)==s.N*s.k
    loads=np.empty((s.N,35,2));maps=np.empty((s.N,35,12))
    shares=np.empty((s.N,2));origins=np.empty((s.N,2,3));rotations=np.empty((s.N,2,3,3))
    F=np.empty(6)
    for i in range(s.N):
        d.ctrl[:]=ctrl[i*s.k]
        mj.mj_step(m,d,nstep=s.k)
        if np.max(abs(d.qpos-q[(i+1)*s.k]))>1e-10:raise ValueError('Reference does not match the nominal model')
        h=np.zeros(m.nv)
        for j,c in enumerate(d.contact):
            a,b=c.geom
            if s.ball not in (a,b) or s.floor in (a,b):continue
            mj.mj_contactForce(m,d,j,F)
            if F[0]<=0.:continue
            other=a if b==s.ball else b
            mj.mj_jac(m,d,Jp,Jr,c.pos,m.geom_bodyid[other])
            h+=(1. if b==s.ball else -1.)*(Jp.T@(c.frame.reshape(3,3).T@F[:3])+Jr.T@(c.frame.reshape(3,3).T@F[3:]))
        h/=s.task.mass
        mj.mj_jacSubtreeCom(m,d,Jp,body)
        dg=Jp.T@delta_g
        loads[i,:,0]=h[:35]
        loads[i,:,1]=h[:35]*ratio_slope+dg[:35]
        for j,gid in enumerate(s.feet):
            rot=d.geom_xmat[gid].reshape(3,3)
            loc=d.geom_xpos[gid]-.008*rot[:,2]
            origins[i,j]=loc;rotations[i,j]=rot
            mj.mj_jac(m,d,Jp,Jr,loc,m.geom_bodyid[gid])
            maps[i,:,6*j:6*j+3]=Jp.T[:35]@rot
            maps[i,:,6*j+3:6*j+6]=Jr.T[:35]@rot
        fz=foot[i*s.k:(i+1)*s.k,:,2].mean(axis=0)
        shares[i]=fz/max(1.,sum(fz))
    return loads,maps,shares,origins,rotations

def force_response(s,loads,maps,shares):
    # Geometry and stance-weighted least squares close the floating-base wrench.
    weights=np.maximum(.0001,shares[:,:,None])**.83*np.asarray((.8,.74,2.,.025,.065,.024))
    D=weights.reshape(len(shares),12)**2
    V=D[:,:,None]*maps[:,:6,:].transpose(0,2,1)
    correction=V@np.linalg.solve(maps[:,:6,:]@V,loads[:,:6])
    response=loads-maps@correction
    if np.max(abs(response[:,:6]))>1e-6:raise RuntimeError('Residual free-base demand')
    du=response[:,6:]/s.m.actuator_gainprm[None,:,0,None]
    du=gaussian_filter1d(du,sigma=2.,axis=0)
    du*=smooth((np.arange(len(du))-32)/18.)[:,None,None]
    return du.transpose(2,0,1)

def redistribution(s,maps,shares,origins,rotations):
    # Opposing reaction changes and cancelling moments on the nominal stance.
    delta=origins[:,1]-origins[:,0]
    axis=delta/np.linalg.norm(delta,axis=1)[:,None]
    basis=[]
    for force in (-axis,np.tile([0.,0.,1.],(s.N,1))):
        moment=-np.cross(delta,force)
        w=np.zeros((s.N,12))
        for j in (0,1):
            rot=rotations[:,j].transpose(0,2,1)
            w[:,6*j:6*j+3]=(1. if j else -1.)*np.einsum('kij,kj->ki',rot,force)
            w[:,6*j+3:6*j+6]=np.einsum('kij,kj->ki',rot,moment)*shares[:,j,None]
        tau=-np.einsum('kij,kj->ki',maps,w)
        if abs(tau[s.cuts[2]:s.cuts[4],:6]).max()>1e-6:raise RuntimeError('Nonzero root in redistribution')
        basis.append(tau[:,6:]/s.m.actuator_gainprm[:,0])
    return np.array(basis)

class Response:
    def __init__(self,s,force,balance):
        self.s=s
        self.force=force
        self.balance=balance
    @classmethod
    def build(cls,s,nominal):
        loads,A,shares,p,Q=linearize_support(s,nominal)
        return cls(s,force_response(s,loads,A,shares),redistribution(s,A,shares,p,Q))
    def commands(self,estimate,settings=(1.,.67,8.,10.)):
        # The estimate carries kg, degrees, then initial transverse millimeters.
        # Transverse offset is a nuisance regressor. It does not increase load.
        gain_up,gain_down,h,v=settings
        e=np.asarray(estimate)
        load=e[0]+4.7*e[1]
        gain=gain_up if load>0. else gain_down
        force=np.einsum('i,ijk->jk',gain*e[:2],self.force)
        pair=np.einsum('i,ijk->jk',max(0.,load)*np.r_[h,v],self.balance)
        du=force+pair*pulse(self.s.tim,30.90,1.47)[:,None]
        if np.any(du[:32]):raise RuntimeError('Pre-observation adjustment')
        return self.s.u+du
