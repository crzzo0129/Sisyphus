"""Load-dependent corrections for rolling30guard. Only NumPy is needed online."""
import numpy as np
from online_load import StartupLoad

def smooth(x):
    z=np.clip(x,0.,1.)
    return (10.+(6.*z-15.)*z)*z**3

def pulse(t,center,width):
    z=(t-center)/width
    return np.where(np.abs(z)<1.,np.cos(z*np.pi*.5)**2,0.)

def step_targets(u,amplitude=.03):
    """Apply the same late hip yaw target to all paired controllers."""
    result=np.array(u,dtype=float,copy=True)
    result[2245:2247,8]+=amplitude
    return result

class PhaseMap:
    """Unit-load maps computed offline from the known nominal plant."""
    def __init__(self,force,balance,dynamic,lateral,times):
        self.t=np.asarray(times)
        self.force=np.asarray(force)
        self.balance=np.asarray(balance)
        self.dynamic=np.asarray(dynamic)
        self.lateral=np.asarray(lateral)
        if self.lateral.shape!=(len(self.t),29):raise ValueError('Missing lateral target map')
        for mat in (self.force,self.balance,self.dynamic):
            if mat.shape!=(2,len(self.t),29):raise ValueError('Unexpected force map size')
        if not np.allclose(self.t,np.arange(3475)*.02,atol=1e-10,rtol=0.):raise ValueError('Requires the 50 Hz reference')
    def save(self,filename):
        np.savez_compressed(filename,force=self.force,balance=self.balance,dynamic=self.dynamic,
                             lateral=self.lateral,times=self.t)
    @classmethod
    def load(cls,filename):
        with np.load(filename,allow_pickle=False) as z:return cls(**dict(z))
    def changes(self,estimate):
        e=np.asarray(estimate,dtype=float);t=self.t
        if e.shape!=(3,) or not np.isfinite(e).all():raise ValueError('Expected three finite estimates')
        load=e[0]+4.7*e[1]
        if abs(load)<.035 and abs(e[0])<.08 and abs(e[1])<.014:return np.zeros_like(self.lateral)
        gain=1. if load>0. else .67+(.50-.67)*smooth((-load-1.1)/1.05)
        pair=np.einsum('i,ijk->jk',max(0.,load)*np.r_[8.,10.],self.balance)
        support=np.einsum('i,ijk->jk',gain*e[:2],self.force)
        raw=support+pair*pulse(t,30.9,1.47)[:,None]
        # Positive equivalent load requires a second redistribution as the
        # shoulder takes over, followed by a small transverse target bias.
        if load>.48:
            strength=smooth((load-.48)/.43)
            frac=np.clip(4.7*e[1]/load,0.,1.)
            amp=max(1.,load)
            raw+=strength*amp*(3.*self.balance[0]+self.balance[1])*pulse(t,33.71,1.48)[:,None]
            raw+=strength*amp*(4.+4.*frac)*self.balance[0]*pulse(t,36.92,1.69)[:,None]
            window=smooth((t-34.36)/1.26)*smooth((39.84-t)/1.26)
            raw+=strength*amp*.004*window[:,None]*self.lateral
        fd=np.einsum('i,ijk->jk',e[:2],self.dynamic)
        raw=raw+(1.-smooth((t-10.85)/.72))[:,None]*(fd-raw)
        raw+=smooth((t-43.12)/.68)[:,None]*(fd-raw)
        # Keep the original right shoulder surface in contact through handoff.
        # Open the left arm by at most 1.26 degrees as rear walking begins.
        raw[:,23]+=.012*smooth((load-.38)/.46)*pulse(t,37.62,.21)
        raw[:,16]+=.022*smooth((abs(load)-.10)/.50)*smooth((t-47.96)/.76)
        if np.any(raw[:32]):raise RuntimeError('Unexpected pre-observation adjustment')
        return raw

class PhaseRuntime:
    """Buffer the first 32 encoder readings, then hold one correction schedule."""
    def __init__(self,observer,phase_map):
        self.sensor=observer
        self.maps=phase_map
        self.corrections=None
        self.next_step=0
    @classmethod
    def load(cls,calibration,maps):
        return cls(StartupLoad.from_file(calibration),PhaseMap.load(maps))
    def compensation(self,angles,step):
        if step==0:
            self.sensor.reset()
            self.next_step=0
            self.corrections=None
        if step!=self.next_step:raise RuntimeError('Expected exactly one call per controller tick')
        self.next_step+=1
        if 0<step<=32:self.sensor.observe(angles)
        if step<32:return np.zeros(29)
        if step==32:self.corrections=self.maps.changes(self.sensor.estimate)
        return self.corrections[step].copy()
