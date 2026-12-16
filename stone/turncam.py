"""Drive the camera independently of a replayed turn, using the actual ball pose."""
import argparse,json,sys,hashlib
import numpy as np
from pathlib import Path
from PIL import Image
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from .dawn import Peak
from .filming import Stage

class Turning(Peak):
    def __init__(self,path,width=1920,delay=0.,evening=True):
        from brace.pivot.scene import Task,make_turn
        a=np.load(path)
        task=Task(**json.loads(str(a['task'])))
        m,_,_=make_turn(task,False)
        self.fps=50
        self.w=width
        self.h=width*9//16
        check=json.loads(path.with_name(path.stem+'_verified.json').read_text())
        for field in ['t','qpos','qvel','ctrl']:
            assert hashlib.sha256(a[field].tobytes()).hexdigest()==check['sha256'][field]
        assert max(check['replay_max_'+k+'_err'] for k in ('q','v','force'))<1.e-8
        assert m.neq==0 and m.nu==29
        assert abs(task.dt-.002)<1.e-10
        n=len(a['ctrl'])
        assert len(a['t']) in (n,n+1)
        self.t=a['t'][:n:10]
        self.q=a['qpos'][::10][:len(self.t)]
        np.testing.assert_allclose(self.t,np.arange(len(self.t))/self.fps,atol=1e-8)
        self.st=Stage(m,task.slope,self.w,self.h,4,4096,dusk=evening)
        # Center and camera only. The body, feet and ball are unfiltered.
        keys=np.array([
            [0.,-36.,18.,6.05,32.,.5,.055],
            [3.8,-27.,9.,4.25,31.,.48,-.015],
            [8.,-11.,4.8,4.1,31.,.48,-.025],
            [11.6,-5.,7.,4.04,31.2,.46,-.03],
            [14.,-6.,10.,3.99,31.5,.45,-.026],
            [17.4,-11.,15.,4.04,31.2,.44,-.01],
            [21.5,-18.,23.,4.36,30.5,.44,.015],
            [25.,-16.,12.,4.0,31.,.46,-.018],
            [28.,-13.,8.,3.94,31.,.44,-.044],
            [31.,-19.,8.,3.97,31.,.45,-.038],
            [35.,-8.,3.4,4.13,30.1,.46,-.036],
            [39.7,1.,1.,4.26,30.,.47,-.034],
            [44.,-10.,3.,4.42,30.7,.47,-.02],
            [49.,-28.,10.,5.09,32.,.46,.035],
            [54.,-46.,17.,7.75,33.,.48,.065]])
        if delay>0.:
            intro=np.array([[-delay,-49.,20.,6.45,32.5,.51,.06],
                            [-.73*delay,-31.,14.,4.84,31.,.51,.018],
                            [-.39*delay,-10.,7.,4.12,31.,.50,-.03],
                            [-.18*delay,-22.,11.,4.85,31.,.50,.02]])
            keys=np.vstack((intro,keys))
        local=self.t-delay
        self.cam=PchipInterpolator(keys[:,0],keys[:,1:],axis=0)(np.clip(local,keys[0,0],54.))
        alpha=self.cam[:,4:5]
        target=self.q[:,:3]*(1.-alpha)+self.q[:,36:39]*alpha
        self.focus=gaussian_filter1d(target,.34*self.fps,axis=0,mode='nearest')+self.cam[:,5:6]*self.st.up

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--frames',nargs='+',type=float)
    p.add_argument('--width',type=int,default=2560)
    p.add_argument('--delay',type=float,default=0.)
    p.add_argument('--daylight',action='store_true')
    a=p.parse_args()
    run=Turning(a.path,a.width,a.delay,not a.daylight)
    if a.frames:
        d=Image.new('RGB',(1440,270*((len(a.frames)+2)//3)))
        for j,t in enumerate(a.frames):
            im=run.frame(round(t*50)).resize((480,270),Image.Resampling.LANCZOS)
            d.paste(im,((j%3)*480,(j//3)*270))
        d.save(a.out)
    else:run.export(a.out)
