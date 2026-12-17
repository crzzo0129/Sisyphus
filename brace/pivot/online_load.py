"""Minimal joint-only runtime estimator. No MuJoCo import or model access."""
import numpy as np

class StartupLoad:
    """Call once after each 20 ms interval, beginning at t=20 ms."""
    def __init__(self,reference,weights):
        self.reference=np.asarray(reference,dtype=np.float64)
        self.weights=np.asarray(weights,dtype=np.float64)
        if self.reference.shape!=(32,29) or self.weights.shape!=(928,3):raise ValueError('Wrong calibration shape')
        self.reset()
    def reset(self):
        self.readings=np.empty_like(self.reference)
        self.observed=0
        self.estimate=None
    def observe(self,angles):
        if self.observed<32:
            z=np.asarray(angles,dtype=np.float64)
            if z.shape!=(29,) or not np.all(np.isfinite(z)):raise ValueError('Expected 29 finite angles in radians')
            self.readings[self.observed]=z
            self.observed+=1
            if self.observed==32:
                self.estimate=((self.readings-self.reference).reshape(-1)*1000.)@self.weights
        # Returns None for the first 31 readings. The estimate then stays fixed.
        return None if self.estimate is None else self.estimate.copy()
    @classmethod
    def fit(cls,reference,examples,labels,ridge=.1,centered=False):
        X=(np.asarray(examples)-np.asarray(reference))*1000.
        if centered:X=X-X.mean(axis=1,keepdims=True)
        X=X.reshape(len(labels),-1)
        K=X.T@np.linalg.solve(X@X.T+ridge*np.eye(len(X)),np.asarray(labels))
        if centered:
            t=K.reshape(32,29,3)
            t-=t.mean(axis=0,keepdims=True)
        return cls(reference,K)
    @classmethod
    def from_file(cls,path,centered=False,ridge=.1):
        with np.load(path,allow_pickle=False) as z:
            if 'examples' in z:return cls.fit(z['reference'],z['examples'],z['labels'],ridge,centered)
            return cls(z['reference'],z['K'])
    def dump(self,path):
        np.savez_compressed(path,reference=self.reference,K=self.weights)
    def compensation(self,angles,step,force,balance):
        """Read q at the start of command step, then return its target delta.

        step=0 uses the resting state and records nothing. At step=32 the
        estimate includes all 32 preceding motion responses. One call per
        command is required, including the 32nd.
        """
        if step==0:self.reset()
        elif step<=32:
            if self.observed!=step-1:raise RuntimeError('Missing or repeated startup tick')
            self.observe(angles)
        if self.estimate is None:
            if step>=32:raise RuntimeError('Startup calibration window incomplete')
            return np.zeros(29)
        est=self.estimate
        load=est[0]+4.7*est[1]
        gain=1. if load>0. else .67
        change=np.einsum('i,ij->j',gain*est[:2],force[:,step])
        phase=(step*.02-30.90)/1.47
        if abs(phase)<1. and load>0.:
            balance_delta=np.einsum('i,ij->j',load*np.array([8.,10.]),balance[:,step])
            change+=balance_delta*np.cos(phase*np.pi*.5)**2
        return change
