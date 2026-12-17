"""Choose a few joint channels using calibration data only."""
from scene import *
from scalar_load import direction
from phase_sweep import setup_variant,batch
from load_observer import design
from itertools import combinations

def kernels():
    n=32
    def window(lo,hi):
        k=np.zeros(n);k[lo:hi]=1./(hi-lo)
        return k
    yield 'end',window(31,32)
    yield 'last_half',window(16,32)
    yield 'whole',window(0,32)
    for cut in (4,8,12,16):
        yield 'contrast_'+str(cut),window(16,32)-window(0,cut)
    yield 'middle_contrast',window(8,16)-window(0,8)

def fit(reference,examples,labels,count=2,bias=.5,jitter=.1):
    """LOO prediction error plus expected sensor error, all units in milliradians."""
    target=labels[:,0]+4.7*labels[:,1]
    data=(examples-reference)*1000.
    indices=np.array(list(combinations(range(29),count)),dtype=int)
    best=None
    for name,k in kernels():
        variance=(bias*k.sum())**2+(jitter**2)*np.dot(k,k)
        X=np.einsum('nkj,k->nj',data,k)
        Z=X[:,indices].transpose(1,0,2)
        hess=Z.transpose(0,2,1)@Z + (1.e-9+(len(X)-1)*variance)*np.eye(count)
        project=np.linalg.solve(hess,Z.transpose(0,2,1))
        coef=project@target
        fitted=np.einsum('kij,kj->ki',Z,coef)
        leverage=np.einsum('kij,kji->ki',Z,project)
        cv=(fitted-target)/(1.-leverage)
        score=np.mean(cv**2,axis=1)+variance*np.sum(coef**2,axis=1)
        j=int(np.argmin(score))
        row=dict(kernel=k,name=name,joints=indices[j],coef=coef[j],training_rmse=np.sqrt(score[j]),
                 constant_gain=abs(k.sum())*np.linalg.norm(coef[j]),iid_gain=np.linalg.norm(k)*np.linalg.norm(coef[j]))
        if best is None or row['training_rmse']<best['training_rmse']:best=row
    return best

class FewJoints:
    """Read a subset of joints, with a temporal average or contrast per channel."""
    def __init__(self,reference,selection):
        self.indices=np.asarray(selection['joints'],int)
        self.reference=np.asarray(reference)[:,self.indices]
        self.coef=np.asarray(selection['coef'])
        self.kernel=np.asarray(selection['kernel'])
        self.direction=direction(design())
    def scalar(self,selected):
        x=(np.asarray(selected)-self.reference)*1e3
        if x.shape!=self.reference.shape:raise ValueError('Wrong selected channel count')
        return float((self.kernel@x)@self.coef)
    def predict(self,angles):
        return self.scalar(np.asarray(angles)[:,self.indices])*self.direction

def calibrate(source='obs40',count=2,bias=.5,jitter=.1):
    with np.load(OUT/(source+'.npz')) as f:
        ref=f['reference']
        selector=fit(ref,f['examples'],f['labels'],count,bias,jitter)
    return FewJoints(ref,selector),selector

def diagnostic(source='obs40'):
    with np.load(OUT/(source+'.npz')) as f:
        labels=f['tests'];series=f['series']
    truth=labels[:,0]+4.7*labels[:,1]
    output=[]
    for bias,jitter in [(0.,.10),(.50,.10)]:
        for count in (1,2,3,4):
            obs,select=calibrate(source,count,bias,jitter)
            estimated=np.array([obs.scalar(t[:,obs.indices]) for t in series])
            error=abs(estimated-truth)
            z=dict(bias=bias,jitter=jitter,count=count,selection=select,mae=error.mean(),maxe=error.max(),
                   corr_mass=np.mean(error[:7]),corr_slope=np.mean(error[7:15]),corr_offset=np.mean(error[15:23]),
                   mixture=np.mean(error[23:]))
            print('bias',bias,'n',count,select['name'],'joints',select['joints'],'gain',np.round(select['coef'],4),
                 'cv/mae/max',np.round([select['training_rmse'],z['mae'],z['maxe']],5),'bias/iid',
                 np.round([select['constant_gain'],select['iid_gain']],5),flush=True)
            output.append(z)
    dump(OUT/'sparse_diagnostic.json',output)
    return output

def run_sparse(system,maps,tag,cases,count=2,bias=.5,jitter=.1):
    s,sv,obs,targets=setup_variant(system,'phase',maps)
    sensor,select=calibrate(count=count,bias=bias,jitter=jitter)
    assert np.array_equal(sensor.reference,obs.reference[:,sensor.indices])
    print('selection',select,'joint names',[s.m.joint(int(k)+1).name for k in sensor.indices],flush=True)
    return batch(s,sv,sensor,targets,conditions=cases,enabled=True,full=True,tag=tag,
                 params=('sparse',count,bias,jitter))
if __name__=='__main__':diagnostic()
